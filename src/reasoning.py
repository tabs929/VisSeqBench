"""Temporal / sequence-reasoning evaluation.

Describing a montage correctly is not only about *what* is present but about
understanding the *order* in which events unfold. This module extracts the
ordered sequence of action canonicals (in mention order) from the reference and
each prediction, then scores how well the model recovered that ordering:

* ``lcs_ratio`` - length of the longest common subsequence of the two action
  sequences, normalised by the reference length. Sensitive to both content and
  order: getting events in the wrong order lowers it.
* ``kendall_tau`` - rank correlation of the shared actions' relative order
  (only defined when >= 2 actions are shared).

These are content-grounded proxies for temporal reasoning that need no extra
annotation, computed entirely from the existing descriptions.
"""

from __future__ import annotations

from typing import Dict, List, Optional

from .preprocess import Normalizer


def _lcs_length(a: List[str], b: List[str]) -> int:
    if not a or not b:
        return 0
    prev = [0] * (len(b) + 1)
    for x in a:
        cur = [0] * (len(b) + 1)
        for j, y in enumerate(b, 1):
            cur[j] = prev[j - 1] + 1 if x == y else max(prev[j], cur[j - 1])
        prev = cur
    return prev[-1]


def _kendall_tau(ref_seq: List[str], gen_seq: List[str]) -> Optional[float]:
    common = [a for a in ref_seq if a in set(gen_seq)]
    if len(set(common)) < 2:
        return None
    ref_rank = {a: i for i, a in enumerate(ref_seq)}
    gen_rank = {a: i for i, a in enumerate(gen_seq)}
    shared = list(dict.fromkeys(common))
    x = [ref_rank[a] for a in shared]
    y = [gen_rank[a] for a in shared]
    try:
        from scipy.stats import kendalltau

        tau, _ = kendalltau(x, y)
        return float(tau) if tau == tau else None  # filter NaN
    except Exception:
        return None


def evaluate_reasoning(
    predictions: Dict[str, str],
    references: Dict[str, str],
    normalizer: Normalizer,
) -> Dict[str, object]:
    images = [img for img in references if img in predictions]
    lcs_ratios: List[float] = []
    taus: List[float] = []
    per_image: Dict[str, Dict[str, Optional[float]]] = {}

    for img in images:
        ref_seq = normalizer.extract(references[img]).action_sequence
        gen_seq = normalizer.extract(predictions[img]).action_sequence

        lcs = _lcs_length(ref_seq, gen_seq)
        ratio = lcs / len(ref_seq) if ref_seq else 0.0
        tau = _kendall_tau(ref_seq, gen_seq)

        lcs_ratios.append(ratio)
        if tau is not None:
            taus.append(tau)
        per_image[img] = {
            "lcs_ratio": ratio,
            "kendall_tau": tau,
            "n_ref_events": len(ref_seq),
            "n_gen_events": len(gen_seq),
        }

    def _mean(xs: List[float]) -> float:
        return sum(xs) / len(xs) if xs else 0.0

    return {
        "lcs_ratio": _mean(lcs_ratios),
        "kendall_tau": _mean(taus) if taus else None,
        "n_images_with_tau": len(taus),
        "per_image": per_image,
    }
