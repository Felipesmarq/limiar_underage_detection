# Dados

Nenhum arquivo desta pasta, além deste README, entra no git (constituição, Art. 2.3). As licenças dos datasets não permitem redistribuição.

## Datasets

| Dataset | Uso no projeto | Origem | Licença / termos | Status |
|---|---|---|---|---|
| UTKFace (Aligned & Cropped) | Treino, validação, k-fold, teste, split `stream` | `UTKFace.tar.gz` (106,6 MB). O link oficial ([susanqq.github.io/UTKFace](https://susanqq.github.io/UTKFace/)) não serve mais o arquivo; cópia em [huggingface.co/datasets/py97/UTKFace-Cropped](https://huggingface.co/datasets/py97/UTKFace-Cropped) | Uso não comercial em pesquisa | Baixado em 2026-12-09. SHA-256 `2c0655397b498e81b82d685ee74bee8c2e4364a5897caf3afec6ea48929024a7` (igual ao etag LFS publicado). 23.708 imagens, 23.703 válidas |
| FG-NET | Teste externo + Leave-One-Person-Out | `FGNET.zip` (46,2 MB). O site original não distribui mais; cópia mantida por Yanwei Fu em [yanweifu.github.io/FG_NET_data](https://yanweifu.github.io/FG_NET_data/) | "Só para pesquisa" (o mantenedor declara não ser dono do dataset) | Baixado em 2026-12-09. SHA-256 `228acddeba96e469f2ded9475ee87f4ab16398de27a2f3ec35a266a46ef2f7fc`. 1.002 imagens de 82 pessoas, 998 com rosto detectado |
| CLAP2016 | Extra (idade aparente), só se sobrar tempo | — | — | Fora do núcleo (Art. 8) |

## Pesos de modelos

Baixados automaticamente para `data/models/`, com SHA-256 conferido (ADR 0007). URLs e hashes versionados em:

- **FaRL ViT-B/16** (`FaRL-Base-Patch16-LAIONFace20M-ep16`, o mesmo do paper) e **CLIP ViT-B/16** (OpenAI): `src/limiar/embeddings/weights.json` (spec 002).
- **YuNet** (detector de rosto do FG-NET): `src/limiar/bootstrap/sources.json` (spec 001).

Enquanto um hash estiver `null` ("a confirmar"), o primeiro download é aceito e o hash observado fica registrado (FaRL/CLIP: `data/models/<arquivo>.sha256`; YuNet: `data/processed/bootstrap_report.json`). Depois de conferir a origem, copie o hash para o JSON correspondente e para esta tabela.

| Modelo | Arquivo | SHA-256 | Licença | Status |
|---|---|---|---|---|
| FaRL ViT-B/16 | `FaRL-Base-Patch16-LAIONFace20M-ep16.pth` (652 MB) | `67b4d6bcad0cd4bdaa302741e05e92eb82ecb334ef92446555b3abd3e3cd3862` | MIT (repositório FacePerceiver/FaRL) | URL e hash confirmados em 2026-12-09 |
| CLIP ViT-B/16 | `clip-vit-b16-openai.open_clip_pytorch_model.bin` (599 MB) | `52bdba61c0cb19e034fc891b15e6f15291d4c06dcceae69b772776c7bc9f8b35` | MIT (repositório openai/CLIP) | URL e hash confirmados em 2026-12-09 |
| YuNet | `face_detection_yunet_2023mar.onnx` (233 KB) | `8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4` | MIT (models/face_detection_yunet/LICENSE do OpenCV Zoo) | URL e hash confirmados em 2026-12-09 |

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
