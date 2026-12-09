"""Figuras e tabelas da EDA (spec 001, R16–R17). Só gráficos estatísticos: nenhum rosto."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from limiar.config import ALL_HEADS  # noqa: E402

ART4_BANDS = [(0, 13, "0–12"), (13, 18, "13–17"), (18, 22, "18–21"), (22, 200, "22+")]
SPLIT_ORDER = ["train", "val", "test", "stream", "external_test"]
GENDER = {0: "masculino", 1: "feminino"}
# Categorias do próprio UTKFace (rótulo do dataset, usado só na análise de viés).
RACE = {0: "branca", 1: "negra", 2: "asiática", 3: "indiana", 4: "outras"}


def load_manifest(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, dtype={"subject_id": "string", "sample_id": "string"})
    for c in ("gender", "race", "fold"):
        df[c] = pd.to_numeric(df[c], errors="coerce").astype("Int64")
    df["face_score"] = pd.to_numeric(df["face_score"], errors="coerce")
    df["faixa"] = pd.cut(
        df["age"], [b[0] for b in ART4_BANDS] + [ART4_BANDS[-1][1]], right=False, labels=[b[2] for b in ART4_BANDS]
    )
    return df


def _save(fig, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return path


def fig_age_distribution(df: pd.DataFrame, path: Path) -> Path:
    fig, ax = plt.subplots(figsize=(7, 3.8))
    bins = np.arange(0, 102, 2)
    for ds, label in (("utkface", "UTKFace"), ("fgnet", "FG-NET")):
        ages = df.loc[df.dataset == ds, "age"]
        if len(ages):
            ax.hist(ages, bins=bins, density=True, alpha=0.55, label=f"{label} (n={len(ages)})")
    for T in (12, 18):
        ax.axvline(T, color="gray", ls="--", lw=0.8)
    ax.set_xlabel("idade (anos)")
    ax.set_ylabel("densidade")
    ax.set_title("1. Distribuição de idades")
    ax.legend()
    return _save(fig, path)


def fig_age_by_split(df: pd.DataFrame, path: Path) -> Path:
    utk = df[df.dataset == "utkface"]
    splits = [s for s in SPLIT_ORDER if s in set(utk.split)]
    fig, ax = plt.subplots(figsize=(7, 3.8))
    bins = np.arange(0, 102, 4)
    for s in splits:
        a = utk.loc[utk.split == s, "age"]
        ax.hist(a, bins=bins, density=True, histtype="step", lw=1.6, label=f"{s} (n={len(a)})")
    ax.set_xlabel("idade (anos)")
    ax.set_ylabel("densidade")
    ax.set_title("2. UTKFace: idades por split (estratificação)")
    ax.legend()
    return _save(fig, path)


def positives_table(df: pd.DataFrame, thresholds=ALL_HEADS) -> pd.DataFrame:
    rows = []
    for (ds, split), g in df.groupby(["dataset", "split"], observed=True):
        for T in thresholds:
            n_pos = int((g.age < T).sum())
            rows.append(
                {"dataset": ds, "split": split, "limiar": T, "n_pos": n_pos,
                 "n_neg": int(len(g) - n_pos), "prevalencia": n_pos / len(g) if len(g) else np.nan}
            )
    return pd.DataFrame(rows)


def fig_prevalence(df: pd.DataFrame, path: Path) -> Path:
    t = positives_table(df)
    t["grupo"] = t.dataset + "/" + t.split
    groups = [g for g in (f"utkface/{s}" for s in SPLIT_ORDER) if g in set(t.grupo)] + (
        ["fgnet/external_test"] if "fgnet/external_test" in set(t.grupo) else []
    )
    fig, ax = plt.subplots(figsize=(8.5, 4))
    width = 0.8 / max(len(groups), 1)
    x = np.arange(len(ALL_HEADS))
    for i, g in enumerate(groups):
        sub = t[t.grupo == g].set_index("limiar").loc[list(ALL_HEADS)]
        bars = ax.bar(x + i * width, sub.prevalencia, width, label=g)
        if g in ("utkface/val", "fgnet/external_test"):
            for b, n in zip(bars, sub.n_pos):
                ax.annotate(str(n), (b.get_x() + b.get_width() / 2, b.get_height()), ha="center", va="bottom", fontsize=7)
    ax.set_xticks(x + width * (len(groups) - 1) / 2, [f"< {T}" for T in ALL_HEADS])
    ax.set_ylabel("fração de menores")
    ax.set_title("3. Prevalência de 'menor de T' por split (n de positivos anotado: val e FG-NET)")
    ax.legend(fontsize=8, ncol=3)
    return _save(fig, path)


def fig_demographics(df: pd.DataFrame, path: Path) -> Path:
    utk = df[df.dataset == "utkface"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    for ax, col, names, title in ((axes[0], "gender", GENDER, "gênero"), (axes[1], "race", RACE, "etnia")):
        tab = pd.crosstab(utk["faixa"], utk[col].map(names), normalize="index")
        tab.plot(kind="bar", stacked=True, ax=ax, rot=0, width=0.75)
        ax.set_xlabel("faixa etária (Art. 4)")
        ax.set_ylabel("proporção")
        ax.set_title(f"4. UTKFace: {title} por faixa")
        ax.legend(fontsize=7, loc="upper left", bbox_to_anchor=(1.01, 1))
    return _save(fig, path)


def fig_fgnet_subjects(df: pd.DataFrame, path: Path) -> Path:
    fg = df[df.dataset == "fgnet"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    per = fg.groupby("subject_id")["age"].agg(["count", "min", "max"]).sort_values(["min", "max"])
    max_count = int(per["count"].max()) if len(per) else 1
    axes[0].hist(per["count"], bins=range(1, max_count + 2), color="C2")
    axes[0].set_xlabel("fotos por pessoa")
    axes[0].set_ylabel("pessoas")
    axes[0].set_title(f"5a. FG-NET: {len(per)} pessoas")
    y = np.arange(len(per))
    axes[1].hlines(y, per["min"], per["max"], color="C2", lw=1.2)
    axes[1].axvline(18, color="gray", ls="--", lw=0.8)
    axes[1].set_xlabel("idade (anos)")
    axes[1].set_ylabel("pessoa (ordenada)")
    axes[1].set_yticks([])
    axes[1].set_title("5b. Faixa de idades coberta por pessoa (LOPO)")
    return _save(fig, path)


def fig_face_score(df: pd.DataFrame, path: Path) -> Path:
    s = df.loc[df.dataset == "fgnet", "face_score"].dropna()
    fig, ax = plt.subplots(figsize=(6, 3.6))
    ax.hist(s, bins=np.linspace(0.5, 1, 26), color="C4")
    ax.set_xlabel("score do YuNet")
    ax.set_ylabel("imagens")
    ax.set_title(f"6. FG-NET: confiança do detector (n={len(s)})")
    return _save(fig, path)


def counts_table(df: pd.DataFrame) -> pd.DataFrame:
    return (
        df.groupby(["dataset", "split", "faixa"], observed=False)
        .size()
        .rename("n")
        .reset_index()
        .query("n > 0")
    )


def generate_all(manifest: Path, out_dir: Path) -> list[Path]:
    df = load_manifest(manifest)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = [
        fig_age_distribution(df, out_dir / "01_distribuicao_idades.png"),
        fig_age_by_split(df, out_dir / "02_idades_por_split.png"),
        fig_prevalence(df, out_dir / "03_prevalencia_por_limiar.png"),
        fig_demographics(df, out_dir / "04_genero_etnia_por_faixa.png"),
        fig_fgnet_subjects(df, out_dir / "05_fgnet_pessoas.png"),
        fig_face_score(df, out_dir / "06_fgnet_score_detector.png"),
    ]
    counts_table(df).to_csv(out_dir / "contagens_por_split.csv", index=False)
    positives_table(df).to_csv(out_dir / "positivos_por_limiar.csv", index=False)
    return paths + [out_dir / "contagens_por_split.csv", out_dir / "positivos_por_limiar.csv"]
