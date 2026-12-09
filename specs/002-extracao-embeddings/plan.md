# 002 — Extração de embeddings: plano

Status: **aprovada** · Spec: [`spec.md`](spec.md)

## 1. Arquivos

| Arquivo | Responsabilidade |
|---|---|
| `src/limiar/embeddings/__init__.py` | Exporta `ImageEncoder`, `load_encoder`, `BACKBONES` |
| `src/limiar/embeddings/weights.json` | Manifesto versionado: para cada backbone, arquivo, URL, SHA-256 esperado (ou `null` = "a confirmar"), chave do state dict, licença e observações |
| `src/limiar/embeddings/weights.py` | `ensure_weights(backbone, models_dir)`: download com `.part`, SHA-256 em blocos, sidecar `.sha256` (R6–R9) |
| `src/limiar/embeddings/encoder.py` | `ImageEncoder`, pré-processamento (R4), `build_vision_tower()`, `load_visual_state_dict()` (R2, R3) e `load_encoder(backbone)` |
| `src/limiar/embeddings/extract.py` | Consulta de pendentes, laço em lotes, upsert, resumo, benchmark e CLI (R10–R15) |
| `tests/unit/test_embeddings_encoder.py` | CA1–CA3 |
| `tests/unit/test_embeddings_weights.py` | CA4 |
| `tests/db/test_extract_db.py` | CA5–CA8 |

## 2. Decisões

- **Só a torre de imagem.** `open_clip.model._build_vision_tower(512, CLIPVisionCfg(layers=12, width=768, patch_size=16, image_size=224), quick_gelu=True)`. A função é privada no open_clip 4.3.0, mas evita instanciar a torre de texto (~63M parâmetros). A versão do pacote está fixada (Art. 7.1). Se a função mudar de nome numa atualização, o teste CA3 quebra e avisa.
- **Mesmo carregador para os dois backbones.** Os nomes da torre de imagem do open_clip são idênticos aos do CLIP da OpenAI (`conv1`, `class_embedding`, `positional_embedding`, `ln_pre`, `transformer.resblocks.N.*`, `ln_post`, `proj`). O carregador:
  1. lê o checkpoint;
  2. desembrulha `state_dict`, se houver;
  3. tira o prefixo `module.`, se houver;
  4. filtra as chaves `visual.*`;
  5. carrega com `strict=True`.

  O arquivo `open_clip_pytorch_model.bin` do CLIP no Hugging Face (`timm/vit_base_patch16_clip_224.openai`) segue o mesmo formato.
- **QuickGELU obrigatório.** Os pesos da OpenAI e do FaRL foram treinados com QuickGELU. Com GELU, o modelo carrega sem erro, mas gera embeddings errados. A configuração `ViT-B-16-quickgelu` do open_clip confirma isso.
- **Pré-processamento próprio com torchvision**, igual ao `image_transform` de validação do open_clip (resize do lado menor, bicúbico, center crop e normalização da OpenAI), mas explícito no código. Assim o `edge-sim` usa exatamente o mesmo.
- **Hash sem dono ("a confirmar").** Na falta de um hash oficial publicado, adotamos a política *trust on first use* por máquina (R8). O hash observado na primeira execução deve ir para o manifesto, e a partir daí qualquer arquivo diferente é rejeitado.
- **Leitura de imagens no processo principal.** São no máximo ~25 mil imagens de 200×200 a algumas centenas de pixels. O custo é dominado pelo forward do ViT (~0,1–0,3 s por imagem em CPU), então paralelizar a leitura não compensa a complexidade.
- **Gravação.** Um `executemany` por lote com `INSERT … ON CONFLICT (sample_id, backbone) DO UPDATE`, o vetor convertido com `::real[]` e um commit por lote.
- **Consulta de pendentes:**
  ```sql
  SELECT s.sample_id, s.file_path
  FROM ml.bootstrap_sample s
  LEFT JOIN ml.bootstrap_embedding e
         ON e.sample_id = s.sample_id AND e.backbone = %(backbone)s
  WHERE (e.sample_id IS NULL OR e.weights_sha256 <> %(sha)s)
    AND (%(include_stream)s OR s.split <> 'stream')
  ORDER BY s.sample_id
  ```

## 3. Custo estimado

O forward de um ViT-B/16 em CPU com 4 threads leva da ordem de 0,1–0,3 s por imagem. Para ~21 mil imagens (UTKFace sem o split `stream`, mais o FG-NET), isso dá ~1–2 h por backbone, ou ~2–4 h para os dois. A medição real (CA9) substitui esta estimativa no plan 000.

## 4. Riscos

- **URLs dos pesos** podem mudar ou exigir autenticação. Nesse caso, o README de dados vai explicar como colocar o arquivo à mão em `data/models/`; o hash continua sendo conferido.
- **Licenças dos pesos** ainda precisam ser confirmadas em `data/README.md`.
