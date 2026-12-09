"""Artefatos gráficos de cada run (spec 004, R12)."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from sklearn.metrics import precision_recall_curve  # noqa: E402

from limiar.evaluation.metrics import confusion  # noqa: E402
from limiar.evaluation.operating_point import decide  # noqa: E402


def confusion_matrix_plot(
    true_age: np.ndarray, threshold_age: int, scores: np.ndarray, operating_threshold: float, path: Path
) -> Path:
    c = confusion(np.asarray(true_age) < threshold_age, decide(scores, operating_threshold))
    m = np.array([[c["tp"], c["fn"]], [c["fp"], c["tn"]]])
    fig, ax = plt.subplots(figsize=(3.6, 3.2))
    ax.imshow(m, cmap="Blues")
    for (i, j), v in np.ndenumerate(m):
        ax.text(j, i, str(v), ha="center", va="center")
    ax.set_xticks([0, 1], [f"pred. < {threshold_age}", f"pred. ≥ {threshold_age}"])
    ax.set_yticks([0, 1], [f"real < {threshold_age}", f"real ≥ {threshold_age}"])
    ax.set_title(f"Cabeça {threshold_age} (t = {operating_threshold:.3f})")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return path


def pr_curves_plot(true_age: np.ndarray, scores_by_head: dict[int, np.ndarray], path: Path) -> Path:
    fig, ax = plt.subplots(figsize=(4.8, 4))
    for T, s in sorted(scores_by_head.items()):
        y = np.asarray(true_age) < T
        if 0 < y.sum() < len(y):
            p, r, _ = precision_recall_curve(y, s)
            ax.plot(r, p, label=f"< {T}")
    ax.axvline(0.99, color="gray", ls="--", lw=0.8)
    ax.set_xlabel("recall")
    ax.set_ylabel("precisão")
    ax.set_xlim(0, 1.01)
    ax.set_ylim(0, 1.01)
    ax.legend(loc="lower left")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return path


def residuals_plot(true_age: np.ndarray, predicted_age: np.ndarray, path: Path) -> Path:
    fig, ax = plt.subplots(figsize=(5, 3.6))
    ax.scatter(true_age, np.asarray(predicted_age) - true_age, s=4, alpha=0.4)
    ax.axhline(0, color="gray", lw=0.8)
    ax.set_xlabel("idade real")
    ax.set_ylabel("predita − real")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return path
