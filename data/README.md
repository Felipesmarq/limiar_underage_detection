# Dados

Nenhum arquivo desta pasta, além deste README, entra no git (constituição, Art. 2.3). As licenças dos datasets não permitem redistribuição.

## Datasets

| Dataset | Uso no projeto | Origem | Licença / termos | Status |
|---|---|---|---|---|
| UTKFace (Aligned & Cropped) | Treino, validação, k-fold, teste, split `stream` | Página oficial do UTKFace | Uso não comercial em pesquisa | Origem exata do arquivo e checksum a registrar |
| FG-NET | Teste externo + Leave-One-Person-Out | **A definir** (não há distribuição oficial ativa) | **A confirmar** | Pendência do plan 000, seção 9 |
| CLAP2016 | Extra (idade aparente), só se sobrar tempo | — | — | Fora do núcleo (Art. 8) |

## Pesos de modelos

| Modelo | Uso | Origem | Licença | Status |
|---|---|---|---|---|
| FaRL ViT-B/16 (`FaRL-Base-Patch16-LAIONFace20M-ep16`, o mesmo do paper) | Backbone principal | Repositório oficial do FaRL | **A confirmar** | Registrar arquivo e SHA-256 |
| CLIP ViT-B/16 | Backbone da contribuição b) | Repositório oficial do CLIP (OpenAI) | **A confirmar** | Registrar arquivo e SHA-256 |
| YuNet | Detecção e recorte de rosto | OpenCV Zoo | **A confirmar** | Registrar arquivo e SHA-256 |

Para cada linha, quando a origem for definida: URL, data do download, nome do arquivo e SHA-256. O modo de obtenção dos arquivos está em discussão no ADR `0007`.

## Estrutura esperada (dentro do volume)

A definir na spec `001-dataset-bootstrap-eda`.
