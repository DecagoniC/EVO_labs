"""Matplotlib helpers shared by the three laboratory reports."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

# A colour-blind-friendly qualitative palette.
PALETTE = [
    "#1f77b4", "#d62728", "#2ca02c", "#9467bd", "#ff7f0e",
    "#17becf", "#8c564b", "#e377c2", "#7f7f7f", "#bcbd22",
]


def setup() -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.labelsize": 10,
        "legend.fontsize": 8,
        "figure.dpi": 120,
        "savefig.dpi": 160,
        "savefig.bbox": "tight",
        "axes.grid": True,
        "grid.alpha": 0.3,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })


def save(fig: plt.Figure, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)


def plot_band(ax, x, curves, label: str, color: str, logy: bool = True,
              alpha: float = 0.18) -> None:
    """Plot mean curve and min-max band for a 2-D array (runs x checkpoints)."""
    curves = np.asarray(curves, dtype=float)
    mean = curves.mean(axis=0)
    lo = curves.min(axis=0)
    hi = curves.max(axis=0)
    ax.plot(x, mean, label=label, color=color, linewidth=1.8)
    ax.fill_between(x, lo, hi, color=color, alpha=alpha, linewidth=0)
    if logy:
        ax.set_yscale("log")


def plot_band_median(ax, x, curves, label: str, color: str, logy: bool = True,
                     alpha: float = 0.15) -> None:
    curves = np.asarray(curves, dtype=float)
    median = np.median(curves, axis=0)
    q25 = np.quantile(curves, 0.25, axis=0)
    q75 = np.quantile(curves, 0.75, axis=0)
    ax.plot(x, median, label=label, color=color, linewidth=1.8)
    ax.fill_between(x, q25, q75, color=color, alpha=alpha, linewidth=0)
    if logy:
        ax.set_yscale("log")
