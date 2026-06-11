"""Standard surface-overlap caption metrics: BLEU, ROUGE-L, METEOR.

These give a familiar point of comparison alongside the custom synonym-graph
metric. All are computed per image and averaged.
"""

from __future__ import annotations

from typing import Dict, List

from . import config  # noqa: F401

import nltk
from nltk.translate.bleu_score import SmoothingFunction, sentence_bleu
from nltk.translate.meteor_score import meteor_score
from rouge_score import rouge_scorer

_SMOOTH = SmoothingFunction().method1
_ROUGE = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)


def _tokens(text: str) -> List[str]:
    return nltk.word_tokenize(text.lower())


def text_metrics(predictions: Dict[str, str], references: Dict[str, str]) -> Dict[str, object]:
    images = [img for img in references if img in predictions]
    bleu, rouge, meteor = [], [], []
    per_image: Dict[str, Dict[str, float]] = {}

    for img in images:
        ref_tok = _tokens(references[img])
        gen_tok = _tokens(predictions[img])

        b = sentence_bleu([ref_tok], gen_tok, smoothing_function=_SMOOTH)
        r = _ROUGE.score(references[img], predictions[img])["rougeL"].fmeasure
        m = meteor_score([ref_tok], gen_tok)

        bleu.append(b); rouge.append(r); meteor.append(m)
        per_image[img] = {"bleu": b, "rougeL": r, "meteor": m}

    def _mean(xs: List[float]) -> float:
        return sum(xs) / len(xs) if xs else 0.0

    return {
        "bleu": _mean(bleu),
        "rougeL": _mean(rouge),
        "meteor": _mean(meteor),
        "per_image": per_image,
    }
