"""Central configuration and offline-cache wiring.

Importing this module sets environment variables so that NLTK, HuggingFace and
Matplotlib all read/write inside the repo's ``.cache`` directory and never try
to reach the network at runtime. The heavy model weights are downloaded once
(see the README); afterwards everything runs fully offline.
"""

from __future__ import annotations

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CACHE_DIR = PROJECT_ROOT / ".cache"
RESULTS_DIR = PROJECT_ROOT / "results"

# Data files (all live in the project root).
DESCRIPTIONS_CSV = PROJECT_ROOT / "dl_description.csv"
ACTION_GRAPH_PKL = PROJECT_ROOT / "dl_action_graph_v1.pkl"
OBJECT_GRAPH_PKL = PROJECT_ROOT / "dl_object_graph_v1.pkl"

# Each entry maps a model display-name to its predictions CSV
# (columns: image_name, description).
MODEL_PREDICTION_CSVS = {
    "ChatGPT-4.1": PROJECT_ROOT / "chatgpt.csv",
    "Claude-3.7-Sonnet": PROJECT_ROOT / "claude.csv",
}

# Model identifiers for the semantic metrics.
EMBEDDING_MODEL = "all-MiniLM-L6-v2"
BERTSCORE_MODEL = "roberta-large"


def _set_default(key: str, value: str) -> None:
    os.environ.setdefault(key, value)


def configure_offline_caches() -> None:
    """Point all third-party caches at the repo and force offline mode."""
    CACHE_DIR.mkdir(exist_ok=True)
    for sub in ("nltk_data", "hf", "mpl", "fontconfig"):
        (CACHE_DIR / sub).mkdir(exist_ok=True)

    _set_default("NLTK_DATA", str(CACHE_DIR / "nltk_data"))
    _set_default("HF_HOME", str(CACHE_DIR / "hf"))
    _set_default("MPLCONFIGDIR", str(CACHE_DIR / "mpl"))
    _set_default("TOKENIZERS_PARALLELISM", "false")
    # Run transformers/sentence-transformers without contacting the hub.
    _set_default("HF_HUB_OFFLINE", "1")
    _set_default("TRANSFORMERS_OFFLINE", "1")

    # Make sure NLTK actually searches our data dir.
    nltk_path = os.environ["NLTK_DATA"]
    try:
        import nltk

        if nltk_path not in nltk.data.path:
            nltk.data.path.insert(0, nltk_path)
    except Exception:  # pragma: no cover - nltk imported lazily elsewhere
        pass


configure_offline_caches()
