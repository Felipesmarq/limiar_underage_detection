# Dados

Nenhum arquivo desta pasta, além deste README, entra no git (constituição, Art. 2.3). As licenças dos datasets não permitem redistribuição.

## Datasets

| Dataset | Uso no projeto | Origem | Licença / termos | Status |
|---|---|---|---|---|
| UTKFace (Aligned & Cropped) | Treino, validação, k-fold, teste, split `stream` | Página oficial do UTKFace | Uso não comercial em pesquisa | Origem exata do arquivo e checksum a registrar |
| FG-NET | Teste externo + Leave-One-Person-Out | **A definir** (não há distribuição oficial ativa) | **A confirmar** | Pendência do plan 000, seção 9 |
| CLAP2016 | Extra (idade aparente), só se sobrar tempo | — | — | Fora do núcleo (Art. 8) |

## Pesos de modelos

Baixados automaticamente para `data/models/`, com SHA-256 conferido (ADR 0007). URLs e hashes versionados em:

- **FaRL ViT-B/16** (`FaRL-Base-Patch16-LAIONFace20M-ep16`, o mesmo do paper) e **CLIP ViT-B/16** (OpenAI): `src/limiar/embeddings/weights.json` (spec 002).
- **YuNet** (detector de rosto do FG-NET): `src/limiar/bootstrap/sources.json` (spec 001).

Enquanto um hash estiver `null` ("a confirmar"), o primeiro download é aceito e o hash observado fica registrado (FaRL/CLIP: `data/models/<arquivo>.sha256`; YuNet: `data/processed/bootstrap_report.json`). Depois de conferir a origem, copie o hash para o JSON correspondente e para esta tabela.

| Modelo | Arquivo | SHA-256 | Licença | Status |
|---|---|---|---|---|
| FaRL ViT-B/16 | `FaRL-Base-Patch16-LAIONFace20M-ep16.pth` | a confirmar | a confirmar | URL a confirmar |
| CLIP ViT-B/16 | `clip-vit-b16-openai.open_clip_pytorch_model.bin` | a confirmar | a confirmar | |
| YuNet | `face_detection_yunet_2023mar.onnx` | a confirmar | a confirmar | URL a confirmar |

## Estrutura do volume

Definida na spec `001-dataset-bootstrap-eda` (plan, seção 2):

```
data/
├── raw/            # você coloca aqui, antes do primeiro `docker compose up` (ADR 0007)
│   ├── UTKFace.tar.gz   (ou a pasta UTKFace/)
│   └── FGNET.zip        (ou a pasta FGNET/)
├── interim/        # extraído dos compactados (descartável)
├── processed/
│   ├── fgnet/           # rostos do FG-NET recortados pelo YuNet
│   ├── manifest.csv     # uma linha por amostra (= ml.bootstrap_sample)
│   └── bootstrap_report.json
└── models/         # pesos baixados: YuNet, FaRL, CLIP
```

Para preparar: `python -m limiar.bootstrap.run` (ou a DAG `bootstrap_dataset`). Os SHA-256 esperados ficam em `src/limiar/bootstrap/sources.json`; enquanto estiverem como `null` ("a confirmar"), o bootstrap avisa e registra o hash observado em `processed/bootstrap_report.json`.
