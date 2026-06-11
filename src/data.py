"""Data loading: reference descriptions, model predictions and synonym graphs.

The synonym graphs were pickled from a notebook, so the pickled objects refer
to ``__main__.ActionGraph`` / ``__main__.ObjectGraph``. We redefine compatible
classes here and use a custom unpickler that resolves those names regardless of
the module they were saved under.
"""

from __future__ import annotations

import pickle
from pathlib import Path
from typing import Dict

import pandas as pd

from . import config


class _SynonymGraphBase:
    """Container matching the structure pickled by the original notebook.

    ``self.graph`` maps a canonical term to a dict whose ``''`` key holds the
    list of single-/multi-word synonyms, e.g.::

        {'wash': {'': ['wash']}, 'look': {'': ['observe', 'stare', ...]}}
    """

    def __init__(self) -> None:
        self.graph: Dict[str, dict] = {}

    def add_path(self, words, synonym):  # kept for pickle/structural parity
        if len(words) == 1:
            word = words[0]
            self.graph.setdefault(word, {})
            self.graph[word][""] = self.graph[word].get("", []) + [synonym]
        else:
            current = words[0]
            for next_word in words[1:-1]:
                self.graph.setdefault(current, {})
                self.graph[current].setdefault(next_word, [])
                current = next_word
            self.graph.setdefault(current, {})
            self.graph[current][words[-1]] = self.graph[current].get(words[-1], []) + [synonym]


class ActionGraph(_SynonymGraphBase):
    pass


class ObjectGraph(_SynonymGraphBase):
    pass


class _GraphUnpickler(pickle.Unpickler):
    """Resolve ActionGraph/ObjectGraph to our classes no matter where saved."""

    def find_class(self, module, name):  # noqa: D401
        if name == "ActionGraph":
            return ActionGraph
        if name == "ObjectGraph":
            return ObjectGraph
        return super().find_class(module, name)


def load_graph(path: Path) -> _SynonymGraphBase:
    with open(path, "rb") as fh:
        return _GraphUnpickler(fh).load()


def load_descriptions(path: Path) -> Dict[str, str]:
    """Load image_name -> reference description."""
    df = pd.read_csv(path, encoding="latin1")
    return {str(r["image_name"]): str(r["description"]) for _, r in df.iterrows()}


def load_predictions(path: Path) -> Dict[str, str]:
    """Load image_name -> generated description for one model."""
    df = pd.read_csv(path, encoding="latin1")
    df.columns = [c.strip().lower() for c in df.columns]
    name_col = "image_name" if "image_name" in df.columns else df.columns[0]
    desc_col = "description" if "description" in df.columns else df.columns[1]
    return {str(r[name_col]): str(r[desc_col]) for _, r in df.iterrows()}


def load_all_predictions() -> Dict[str, Dict[str, str]]:
    """Load every configured model's predictions, skipping missing files."""
    out: Dict[str, Dict[str, str]] = {}
    for model, csv_path in config.MODEL_PREDICTION_CSVS.items():
        if Path(csv_path).exists():
            out[model] = load_predictions(csv_path)
    return out
