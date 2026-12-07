"""Figures logged as MLflow artifacts."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402


def plot_f1_curve(
    quarterly: pd.DataFrame, f1_ref: float, threshold: float, title: str, path: Path
) -> Path:
    """Line plot of quarterly Macro F1 with the reference level and quality threshold."""
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.plot(quarterly["quarter"], quarterly["macro_f1"], marker="o", label="Macro F1")
    ax.axhline(f1_ref, linestyle="--", color="grey", label=f"f1_ref = {f1_ref:.3f}")
    ax.axhline(threshold, linestyle=":", color="red", label=f"threshold = {threshold:.3f}")
    ax.set_title(title)
    ax.set_ylabel("Macro F1")
    ax.tick_params(axis="x", rotation=45)
    ax.legend(loc="lower left")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path
