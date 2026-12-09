# 001 — Bootstrap do dataset e EDA: plano

Status: **aprovada** · Spec: [`spec.md`](spec.md)

## 1. Arquivos

| Arquivo | Responsabilidade |
|---|---|
| `src/limiar/bootstrap/sources.json` | Nome esperado, SHA-256 (ou `null` = "a confirmar") e origem de cada fonte: UTKFace, FG-NET e o ONNX do YuNet |
| `src/limiar/bootstrap/sources.py` | Carrega `sources.json`, localiza as fontes em `data/raw/`, confere o SHA-256 e baixa o YuNet se faltar |
| `src/limiar/bootstrap/archives.py` | Extração segura de `.tar.gz` e `.zip` para `data/interim/`, idempotente (pula se o marcador `.extraido-<sha>` existir) |
| `src/limiar/bootstrap/utkface.py` | Parser de nomes e lista de amostras |
| `src/limiar/bootstrap/fgnet.py` | Parser de nomes, recorte e lista de amostras |
| `src/limiar/bootstrap/faces.py` | `FaceDetector` (protocolo), `YuNetDetector` e `square_crop()` |
| `src/limiar/bootstrap/splits.py` | Splits estratificados e folds (seed 42) |
| `src/limiar/bootstrap/store.py` | Manifesto CSV atômico e upsert em `ml.bootstrap_sample` |
| `src/limiar/bootstrap/run.py` | CLI `python -m limiar.bootstrap.run`, que orquestra tudo e escreve o relatório |
| `src/limiar/eda/figures.py` | As 6 figuras e as 2 tabelas do R16 |
| `src/limiar/eda/__main__.py` | CLI `python -m limiar.eda [--manifest] [--out]` |
| `notebooks/01_eda.ipynb` | Narrativa da EDA chamando `limiar.eda.figures` |
| `tests/unit/test_bootstrap_*.py`, `tests/unit/test_eda.py`, `tests/db/test_bootstrap_store.py` | Critérios CA1–CA8 |

## 2. Estrutura do volume de dados

```
data/
├── raw/                    # o usuário coloca aqui (ADR 0007)
│   ├── UTKFace.tar.gz      # ou UTKFace/
│   └── FGNET.zip           # ou FGNET/
├── interim/                # extraído dos compactados (descartável)
├── processed/
│   ├── fgnet/<nome>.jpg    # recortes do YuNet
│   ├── manifest.csv
│   └── bootstrap_report.json
└── models/                 # pesos: YuNet (001), FaRL e CLIP (002)
```

O `file_path` do banco é relativo a `data/` (`limiar.settings.relative_data_path`). Exemplos: `interim/utkface/UTKFace/25_0_2_20170116174525125.jpg.chip.jpg` e `processed/fgnet/001A02.jpg`.

## 3. Decisões

- **Estratos dos splits:** as 12 faixas da Eq. 7 (`limiar.training.sampling.age_bins`). Em cada faixa: permutação com `np.random.default_rng(42)` e cortes em 70/80/90%, arredondados. Os folds são estratificados à mão: dentro de cada faixa, o `train` é permutado com o mesmo gerador e recebe folds em rodízio (0, 1, 2, 3, 4, 0, …). É o mesmo resultado de um `StratifiedKFold(5, shuffle=True)`, mas funciona também em faixas com menos de 5 amostras e garante tamanhos que diferem em no máximo 1 (CA4).
- **Ordem canônica:** as amostras são ordenadas por `sample_id` antes de sortear. Assim, o resultado não depende da ordem em que o sistema de arquivos lista os arquivos.
- **FG-NET sem rosto:** o limiar de score do YuNet é 0,5 (o padrão do OpenCV Zoo é 0,9, alto demais para fotos antigas escaneadas). O tamanho de entrada do detector acompanha cada imagem (`setInputSize`).
- **Upsert:** `INSERT … ON CONFLICT (sample_id) DO UPDATE SET …` em todas as colunas, com `executemany` num único commit. `created_at` fica com o valor original.
- **Hash "a confirmar":** sem hash esperado, o comando registra o hash observado em `bootstrap_report.json → fontes[].sha256_observado` e avisa no log. Isso cumpre o ADR 0007 sem travar o primeiro uso. Depois que o hash é confirmado e versionado, qualquer divergência falha.
- **Figuras sem rostos** (R17): só gráficos estatísticos, em matplotlib com backend Agg.

## 4. Riscos

- **Cópias do FG-NET variam:** a extensão (`.JPG` × `.jpg`), a pasta interna (`FGNET/images/` ou `images/`) e sufixos de letra mudam de uma cópia para outra. O parser procura imagens recursivamente e aceita os dois casos da extensão.
- **Pouca gente entre 13 e 17 anos no UTKFace:** a figura 3 e a tabela de positivos tornam isso visível. É um dado do problema, não um defeito.
