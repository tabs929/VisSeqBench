"""Transformer-based semantic metrics: BERTScore and embedding cosine.

These capture meaning-level agreement that surface n-gram metrics miss (e.g.
"a kid cleans plates" vs "a child washes dishes"). Models are loaded from the
local HuggingFace cache; nothing touches the network at runtime.

Both functions degrade gracefully: if the model weights are not cached, they
return ``None`` scores and a note rather than raising, so the rest of the
pipeline still runs.
"""

from __future__ import annotations

from typing import Dict, List, Optional

from . import config


def _images(predictions: Dict[str, str], references: Dict[str, str]) -> List[str]:
    return [img for img in references if img in predictions]


def bertscore_metrics(
    predictions: Dict[str, str],
    references: Dict[str, str],
    model_type: str = config.BERTSCORE_MODEL,
) -> Dict[str, object]:
    images = _images(predictions, references)
    try:
        from bert_score import score as bert_score_fn
    except Exception as exc:  # pragma: no cover
        return {"available": False, "note": f"bert_score import failed: {exc}"}

    cands = [predictions[i] for i in images]
    refs = [references[i] for i in images]
    try:
        P, R, F = bert_score_fn(
            cands, refs, model_type=model_type, lang="en", verbose=False,
        )
    except Exception as exc:
        return {"available": False, "note": f"bertscore failed: {exc}"}

    per_image = {
        img: {"bertscore_f1": float(f), "bertscore_p": float(p), "bertscore_r": float(r)}
        for img, p, r, f in zip(images, P.tolist(), R.tolist(), F.tolist())
    }
    return {
        "available": True,
        "bertscore_f1": float(F.mean()),
        "bertscore_precision": float(P.mean()),
        "bertscore_recall": float(R.mean()),
        "per_image": per_image,
    }


_EMBED_MODEL = None


def _get_embed_model(name: str):
    global _EMBED_MODEL
    if _EMBED_MODEL is None:
        from sentence_transformers import SentenceTransformer

        _EMBED_MODEL = SentenceTransformer(name)
    return _EMBED_MODEL


def embedding_cosine_metrics(
    predictions: Dict[str, str],
    references: Dict[str, str],
    model_name: str = config.EMBEDDING_MODEL,
) -> Dict[str, object]:
    images = _images(predictions, references)
    try:
        import numpy as np

        model = _get_embed_model(model_name)
    except Exception as exc:  # pragma: no cover
        return {"available": False, "note": f"embedding model unavailable: {exc}"}

    ref_emb = model.encode([references[i] for i in images], normalize_embeddings=True)
    gen_emb = model.encode([predictions[i] for i in images], normalize_embeddings=True)
    sims = (ref_emb * gen_emb).sum(axis=1)

    per_image = {img: {"embed_cosine": float(s)} for img, s in zip(images, sims)}
    return {
        "available": True,
        "embed_cosine": float(sims.mean()),
        "per_image": per_image,
    }
