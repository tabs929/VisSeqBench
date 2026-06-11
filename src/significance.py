"""Bootstrap confidence intervals and paired model comparisons.

With only a handful of evaluated images, point estimates are noisy, so we
report 95% bootstrap CIs for each metric and a paired bootstrap test for the
difference between two models on the same images.
"""

from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np


def bootstrap_ci(
    values: List[float], n_boot: int = 10000, alpha: float = 0.05, seed: int = 0
) -> Tuple[float, float, float]:
    """Return (mean, lo, hi) percentile bootstrap CI for a list of per-image scores."""
    arr = np.asarray([v for v in values if v is not None], dtype=float)
    if arr.size == 0:
        return 0.0, 0.0, 0.0
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, arr.size, size=(n_boot, arr.size))
    means = arr[idx].mean(axis=1)
    lo, hi = np.percentile(means, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(arr.mean()), float(lo), float(hi)


def paired_bootstrap(
    scores_a: Dict[str, float],
    scores_b: Dict[str, float],
    n_boot: int = 10000,
    seed: int = 0,
) -> Dict[str, float]:
    """Paired bootstrap test that model A != model B on shared images.

    Returns the mean difference (A - B) and a two-sided p-value (fraction of
    bootstrap resamples whose mean difference has the opposite sign / is zero).
    """
    images = [i for i in scores_a if i in scores_b]
    diffs = np.asarray(
        [scores_a[i] - scores_b[i] for i in images if scores_a[i] is not None and scores_b[i] is not None],
        dtype=float,
    )
    if diffs.size == 0:
        return {"mean_diff": 0.0, "p_value": 1.0, "n": 0}

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, diffs.size, size=(n_boot, diffs.size))
    boot_means = diffs[idx].mean(axis=1)
    observed = diffs.mean()
    # Two-sided p: how often the resampled mean crosses zero relative to obs.
    if observed >= 0:
        p = float(np.mean(boot_means <= 0) * 2)
    else:
        p = float(np.mean(boot_means >= 0) * 2)
    return {"mean_diff": float(observed), "p_value": min(p, 1.0), "n": int(diffs.size)}
