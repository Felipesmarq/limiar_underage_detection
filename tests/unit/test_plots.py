import numpy as np

from limiar.evaluation import plots


def test_plots_are_written(tmp_path):
    ages = np.array([5, 10, 16, 20, 30, 50])
    s = np.array([0.9, 0.8, 0.6, 0.4, 0.2, 0.1])
    for f in (
        plots.confusion_matrix_plot(ages, 18, s, 0.5, tmp_path / "c.png"),
        plots.pr_curves_plot(ages, {18: s, 12: s}, tmp_path / "pr.png"),
        plots.residuals_plot(ages, ages + 1.0, tmp_path / "r.png"),
    ):
        assert f.exists() and f.stat().st_size > 1000
