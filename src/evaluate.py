"""End-to-end orchestration: run every metric for every model.

Produces a tidy results structure (and a pandas summary table) plus the
per-image score vectors needed for significance testing.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional

import pandas as pd

from . import config, data
from .metrics_keyword import evaluate_keywords
from .metrics_semantic import bertscore_metrics, embedding_cosine_metrics
from .metrics_text import text_metrics
from .preprocess import Normalizer
from .reasoning import evaluate_reasoning


@dataclass
class ModelEvaluation:
    model: str
    n_images: int
    summary: Dict[str, Optional[float]]
    per_image: Dict[str, Dict[str, float]] = field(default_factory=dict)


def _merge_per_image(target: Dict[str, Dict[str, float]], source: Dict[str, Dict]) -> None:
    for img, scores in source.items():
        target.setdefault(img, {}).update(
            {k: v for k, v in scores.items() if isinstance(v, (int, float)) or v is None}
        )


def evaluate_model(
    model: str,
    predictions: Dict[str, str],
    references: Dict[str, str],
    normalizer: Normalizer,
    semantic: bool = True,
) -> ModelEvaluation:
    images = [i for i in references if i in predictions]

    kw = evaluate_keywords(predictions, references, normalizer)
    txt = text_metrics(predictions, references)
    rsn = evaluate_reasoning(predictions, references, normalizer)

    summary: Dict[str, Optional[float]] = {
        "action_f1_macro": kw.action_macro.f1,
        "action_precision_macro": kw.action_macro.precision,
        "action_recall_macro": kw.action_macro.recall,
        "object_f1_macro": kw.object_macro.f1,
        "object_precision_macro": kw.object_macro.precision,
        "object_recall_macro": kw.object_macro.recall,
        "action_f1_micro": kw.action_micro.f1,
        "object_f1_micro": kw.object_micro.f1,
        "bleu": txt["bleu"],
        "rougeL": txt["rougeL"],
        "meteor": txt["meteor"],
        "lcs_ratio": rsn["lcs_ratio"],
        "kendall_tau": rsn["kendall_tau"],
    }

    per_image: Dict[str, Dict[str, float]] = {}
    _merge_per_image(per_image, kw.per_image)
    _merge_per_image(per_image, txt["per_image"])
    _merge_per_image(per_image, rsn["per_image"])

    if semantic:
        bs = bertscore_metrics(predictions, references)
        if bs.get("available"):
            summary["bertscore_f1"] = bs["bertscore_f1"]
            _merge_per_image(per_image, bs["per_image"])
        emb = embedding_cosine_metrics(predictions, references)
        if emb.get("available"):
            summary["embed_cosine"] = emb["embed_cosine"]
            _merge_per_image(per_image, emb["per_image"])

    return ModelEvaluation(model=model, n_images=len(images), summary=summary, per_image=per_image)


def run_all(semantic: bool = True) -> Dict[str, ModelEvaluation]:
    references = data.load_descriptions(config.DESCRIPTIONS_CSV)
    action_graph = data.load_graph(config.ACTION_GRAPH_PKL)
    object_graph = data.load_graph(config.OBJECT_GRAPH_PKL)
    normalizer = Normalizer(action_graph, object_graph)

    preds_by_model = data.load_all_predictions()
    results: Dict[str, ModelEvaluation] = {}
    for model, preds in preds_by_model.items():
        results[model] = evaluate_model(model, preds, references, normalizer, semantic=semantic)
    return results


def summary_table(results: Dict[str, ModelEvaluation]) -> pd.DataFrame:
    rows = []
    for model, ev in results.items():
        row = {"model": model, "n_images": ev.n_images}
        row.update(ev.summary)
        rows.append(row)
    df = pd.DataFrame(rows).set_index("model")
    return df.round(4)
