"""VisSeqBench — visual-sequence benchmarking for multimodal LLMs.

Public API is intentionally small; import the submodules you need:

    from src import data, preprocess, evaluate

See ``run_evaluation.py`` for the end-to-end driver.
"""

from . import config  # noqa: F401  (side effect: configures offline caches)

__all__ = ["config"]
