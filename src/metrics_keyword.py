"""Synonym-graph keyword metrics (the project's signature metric, fixed).

Improvements over the original implementation:

* Actions and objects are genuinely separated (see ``preprocess``).
* Scores are computed **per image** then averaged (macro), instead of pooling
  every keyword from every image into one global set. Per-image scores also
  enable variance reporting and significance testing.
* Both macro (mean of per-image F1) and micro (pooled TP/FP/FN) are returned,
  since they answer different questions.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Set

from .preprocess import Normalizer


@dataclass
class PRF:
    precision: float
    recall: float
    f1: float


def prf(pred: Set[str], gold: Set[str]) -> PRF:
    tp = len(pred & gold)
    precision = tp / len(pred) if pred else 0.0
    recall = tp / len(gold) if gold else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    return PRF(precision, recall, f1)


@dataclass
class KeywordResult:
    # macro = mean over images; micro = pooled counts
    action_macro: PRF
    object_macro: PRF
    action_micro: PRF
    object_micro: PRF
    per_image: Dict[str, Dict[str, float]]  # image -> {action_f1, object_f1, ...}


def evaluate_keywords(
    predictions: Dict[str, str],
    references: Dict[str, str],
    normalizer: Normalizer,
) -> KeywordResult:
    images = [img for img in references if img in predictions]

    a_p: List[float] = []
    a_r: List[float] = []
    a_f: List[float] = []
    o_p: List[float] = []
    o_r: List[float] = []
    o_f: List[float] = []
    per_image: Dict[str, Dict[str, float]] = {}

    # Accumulators for micro scoring.
    a_tp = a_fp = a_fn = 0
    o_tp = o_fp = o_fn = 0

    for img in images:
        ref = normalizer.extract(references[img])
        gen = normalizer.extract(predictions[img])

        pa = prf(gen.actions, ref.actions)
        po = prf(gen.objects, ref.objects)

        a_p.append(pa.precision); a_r.append(pa.recall); a_f.append(pa.f1)
        o_p.append(po.precision); o_r.append(po.recall); o_f.append(po.f1)

        a_tp += len(gen.actions & ref.actions)
        a_fp += len(gen.actions - ref.actions)
        a_fn += len(ref.actions - gen.actions)
        o_tp += len(gen.objects & ref.objects)
        o_fp += len(gen.objects - ref.objects)
        o_fn += len(ref.objects - gen.objects)

        per_image[img] = {
            "action_f1": pa.f1,
            "action_precision": pa.precision,
            "action_recall": pa.recall,
            "object_f1": po.f1,
            "object_precision": po.precision,
            "object_recall": po.recall,
            "n_ref_actions": len(ref.actions),
            "n_ref_objects": len(ref.objects),
        }

    def _mean(xs: List[float]) -> float:
        return sum(xs) / len(xs) if xs else 0.0

    def _micro(tp: int, fp: int, fn: int) -> PRF:
        p = tp / (tp + fp) if (tp + fp) else 0.0
        r = tp / (tp + fn) if (tp + fn) else 0.0
        f = 2 * p * r / (p + r) if (p + r) else 0.0
        return PRF(p, r, f)

    return KeywordResult(
        action_macro=PRF(_mean(a_p), _mean(a_r), _mean(a_f)),
        object_macro=PRF(_mean(o_p), _mean(o_r), _mean(o_f)),
        action_micro=_micro(a_tp, a_fp, a_fn),
        object_micro=_micro(o_tp, o_fp, o_fn),
        per_image=per_image,
    )
