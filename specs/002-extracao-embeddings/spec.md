# 002 — Extração de embeddings (FaRL e CLIP)

Status: **concluída** · Depende de: 001 (`ml.bootstrap_sample` e imagens recortadas), constituição Art. 1, 2, 7, ADRs 0001, 0007, 0011 · Usada por: 004 (treino), 005 (edge-sim), 007 (DAG `extract_embeddings`)

## 1. Por quê

Todo o aprendizado do projeto acontece sobre embeddings de backbones congelados (ADR 0001). Cada imagem passa pelo backbone **uma única vez**, e o vetor fica guardado com o hash dos pesos que o gerou (Art. 7.3). Se os pesos mudarem, a extração é refeita; se não mudarem, nada é recalculado.

O mesmo codificador é usado pelo `edge-sim` (spec 005). Por isso ele é um componente reutilizável, e não um script de notebook: o embedding do totem precisa ser idêntico ao do treino, com o mesmo pré-processamento e o mesmo hash.

## 2. Escopo

- **Dentro:**
  - codificador de imagem para `farl-vit-b16` e `clip-vit-b16`;
  - download dos pesos com verificação de SHA-256;
  - extração em lote de `ml.bootstrap_sample` para `ml.bootstrap_embedding`, com cache por hash;
  - CLI com modo de benchmark.
- **Fora:**
  - detecção e recorte de rosto (spec 001 no bootstrap, spec 005 no edge);
  - augmentation (ADR 0011);
  - fine-tuning (ADR 0001);
  - a DAG do Airflow (spec 007 chama a CLI desta spec).

## 3. Histórias

- **H1 — Pipeline.** Como a DAG `extract_embeddings`, eu rodo um comando por backbone e, ao final, toda amostra elegível tem um embedding gravado com o hash dos pesos atuais. Se o comando cair no meio, rodar de novo continua de onde parou.
- **H2 — Desenvolvedor.** Como dev, antes de rodar tudo, eu meço quantas imagens por segundo a minha CPU extrai, para estimar o tempo total (pendência do plan 000).
- **H3 — Edge.** Como o `edge-sim`, eu carrego o mesmo codificador e recebo vetores normalizados de 512 dimensões, mais o `weights_sha256` que vai no payload MQTT (`contracts/mqtt/embedding_event.schema.json`).

## 4. Requisitos

### Codificador

- **R1 — Interface.** `ImageEncoder` com:
  - `name` (`farl-vit-b16` | `clip-vit-b16`);
  - `weights_sha256` (64 hex minúsculos);
  - `embedding_dim` (512);
  - `encode(images: list[PIL.Image]) -> np.ndarray` (n, 512), float32, com cada linha L2-normalizada (|‖v‖₂ − 1| < 1e-3, a mesma tolerância do ingestor).
- **R2 — Arquitetura.** Só a torre de imagem do CLIP ViT-B/16, com QuickGELU (a ativação dos pesos originais da OpenAI e do FaRL), via `open_clip`. A torre de texto não é instanciada.
- **R3 — Pesos.**
  - `farl-vit-b16`: checkpoint `FaRL-Base-Patch16-LAIONFace20M-ep16` (o do paper), no formato do CLIP da OpenAI dentro da chave `state_dict`.
  - `clip-vit-b16`: pesos `openai` do CLIP ViT-B/16.
  - Em ambos, só as chaves `visual.*` são usadas, e o carregamento é estrito: uma chave faltando ou sobrando na torre de imagem é erro.
- **R4 — Pré-processamento** (igual ao do CLIP): conversão para RGB (as imagens do FG-NET podem vir em tons de cinza), orientação EXIF aplicada, resize do lado menor para 224 (bicúbico), center crop 224×224, normalização com média e desvio da OpenAI.
- **R5 — Determinismo.** `eval()`, `torch.no_grad()` e número de threads fixo (padrão 4). As mesmas imagens com os mesmos pesos dão os mesmos vetores.

### Pesos e hash

- **R6 — Local e manifesto.** Os pesos ficam em `<LIMIAR_DATA_DIR>/models/`, fora do git (Art. 2.3, ADR 0007). URL, nome do arquivo e SHA-256 esperado de cada backbone ficam num manifesto versionado (`src/limiar/embeddings/weights.json`).
- **R7 — Download.** Se o arquivo não existir, ele é baixado automaticamente: primeiro para `.part`, renomeado só depois de completo. Nada de passo manual (ADR 0007).
- **R8 — Verificação.**
  - Se o manifesto tem SHA-256 e o arquivo não confere, é erro, e o arquivo baixado é descartado.
  - Se o manifesto ainda não tem hash (valor "a confirmar"), o hash observado é aceito, gravado em `<arquivo>.sha256` ao lado dos pesos e cobrado nas execuções seguintes. Um aviso diz para levar esse hash ao manifesto.
- **R9 — Identidade.** O `weights_sha256` do codificador é sempre o SHA-256 do arquivo de pesos de fato carregado.

### Extração

- **R10 — O que é extraído.** As amostras de `ml.bootstrap_sample` sem embedding para o backbone, ou com embedding de outro `weights_sha256`. Por padrão, o split `stream` fica de fora: ele é da demonstração ao vivo, e o edge extrai o próprio embedding. Ele entra com `--include-stream`.
- **R11 — Gravação.** Upsert em `ml.bootstrap_embedding` por `(sample_id, backbone)`. Hash igual é pulado; hash diferente substitui a linha. O commit é feito a cada lote, para que uma interrupção perca no máximo um lote.
- **R12 — Falhas por imagem.** Arquivo ausente ou ilegível não derruba a extração: a amostra é pulada, contada e listada no resumo. A CLI sai com código 1 se houve alguma falha, para a DAG marcar a tarefa.
- **R13 — Privacidade.** Nenhuma imagem é gravada no banco nem em log, só o `sample_id` (Art. 2.2).

### CLI

- **R14.** `python -m limiar.embeddings.extract --backbone {farl-vit-b16|clip-vit-b16}`, com as opções:
  - `[--limit N]`
  - `[--batch-size 32]`
  - `[--threads 4]`
  - `[--include-stream]`
  - `[--database-url URL]`
  - `[--benchmark N]`

  Mostra o progresso (feitas/total e imagens/s) e, ao final, o resumo (extraídas, puladas, falhas e tempo).
- **R15 — Benchmark.** `--benchmark N` codifica N imagens pendentes **sem gravar** e imprime imagens/s e o tempo projetado para todas as pendentes.

## 5. Critérios de aceite

| ID | Critério | Como verificar |
|---|---|---|
| CA1 | O codificador devolve (n, 512) float32 com norma 1 (tolerância 1e-3), também para imagens em tons de cinza e de tamanhos diferentes | Teste de unidade com torre ViT-B/16 inicializada aleatoriamente |
| CA2 | Duas chamadas com as mesmas imagens dão vetores idênticos | Teste de unidade |
| CA3 | O carregamento de um checkpoint no formato OpenAI (`state_dict` com `visual.*` e chaves de texto) preenche a torre de imagem; uma chave visual faltando é erro | Teste com checkpoint sintético |
| CA4 | Arquivo com SHA-256 diferente do manifesto → erro e arquivo descartado; sem hash no manifesto → `.sha256` gravado e cobrado depois | Teste com download via `file://` |
| CA5 | A extração grava um embedding por amostra elegível, pula `stream` por padrão e pula amostras já extraídas com o mesmo hash | Teste com Postgres descartável (marca `db`) |
| CA6 | Com outro `weights_sha256`, a extração substitui as linhas antigas | Teste com banco |
| CA7 | Imagem ausente não interrompe a extração, aparece no resumo, e a CLI sai com código 1 | Teste com banco |
| CA8 | `--benchmark` não grava nada e imprime imagens/s | Teste com banco |
| CA9 | Com os pesos reais do FaRL, o benchmark de 500 imagens do UTKFace é medido e registrado no plan 000 | Manual, quando os dados e os pesos estiverem disponíveis |
