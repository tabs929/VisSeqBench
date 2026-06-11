"""Plots for the benchmark: grouped metric bars and a per-image F1 heatmap."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List

from . import config

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from .evaluate import ModelEvaluation  # noqa: E402

_HEADLINE_METRICS = [
    "action_f1_macro",
    "object_f1_macro",
    "meteor",
    "rougeL",
    "lcs_ratio",
    "bertscore_f1",
    "embed_cosine",
]


def plot_metric_bars(results: Dict[str, ModelEvaluation], out_path: Path) -> Path:
    models = list(results.keys())
    metrics = [m for m in _HEADLINE_METRICS if any(m in results[mod].summary for mod in models)]

    x = np.arange(len(metrics))
    width = 0.8 / max(len(models), 1)

    fig, ax = plt.subplots(figsize=(11, 5.5))
    for i, model in enumerate(models):
        vals = [results[model].summary.get(m) or 0.0 for m in metrics]
        bars = ax.bar(x + i * width, vals, width, label=model)
        ax.bar_label(bars, fmt="%.2f", fontsize=7, padding=2)

    ax.set_xticks(x + width * (len(models) - 1) / 2)
    ax.set_xticklabels([m.replace("_", "\n") for m in metrics], fontsize=8)
    ax.set_ylabel("Score")
    ax.set_ylim(0, 1.0)
    ax.set_title("VisSeqBench — visual-sequence description benchmark")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def plot_per_image_heatmap(
    results: Dict[str, ModelEvaluation], metric: str, out_path: Path
) -> Path:
    models = list(results.keys())
    images: List[str] = sorted({img for ev in results.values() for img in ev.per_image})
    matrix = np.array(
        [[results[m].per_image.get(img, {}).get(metric, np.nan) for img in images] for m in models],
        dtype=float,
    )

    fig, ax = plt.subplots(figsize=(max(8, len(images) * 0.7), 2 + len(models)))
    im = ax.imshow(matrix, aspect="auto", cmap="viridis", vmin=0, vmax=1)
    ax.set_yticks(range(len(models)))
    ax.set_yticklabels(models)
    ax.set_xticks(range(len(images)))
    ax.set_xticklabels([img.replace("rw_", "").replace(".png", "") for img in images],
                       rotation=90, fontsize=7)
    ax.set_title(f"Per-image {metric}")
    for r in range(matrix.shape[0]):
        for c in range(matrix.shape[1]):
            if not np.isnan(matrix[r, c]):
                ax.text(c, r, f"{matrix[r, c]:.2f}", ha="center", va="center",
                        color="white", fontsize=6)
    fig.colorbar(im, ax=ax, fraction=0.025)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path
