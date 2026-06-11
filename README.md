# VisSeqBench

**Visual Sequence Benchmark** — an automated, multi-metric framework for
benchmarking multimodal LLMs on **dense visual-sequence description** — given a
montage of temporally-ordered video frames, how well does a model describe the
objects, the actions, and the *order* in which events unfold, relative to human
reference descriptions?

Developed as a CSCI 544 (NLP) course project. The framework evaluates
**ChatGPT-4.1** and **Claude-3.7-Sonnet** today and
accepts any additional model by dropping in a predictions CSV.

---

## What it measures

| Family | Metric | What it captures |
|--------|--------|------------------|
| **Synonym-graph keyword F1** (signature metric) | action & object precision/recall/F1 | synonym-aware overlap of the *actions* and *objects* a model reports vs. the reference |
| **Surface overlap** | BLEU, ROUGE-L, METEOR | classic n-gram / alignment caption metrics |
| **Semantic** (HuggingFace Transformers) | BERTScore (roberta-large), sentence-embedding cosine (all-MiniLM-L6-v2) | meaning-level agreement that survives paraphrase |
| **Temporal reasoning** | event-order LCS ratio, Kendall's τ | whether the model recovered the *sequence* of events, not just their presence |
| **Statistics** | 95% bootstrap CIs, paired bootstrap test | are model differences real given only a few images? |

### How actions vs. objects are separated (the core methodological fix)

The two synonym graphs (`dl_action_graph_v1.pkl`, `dl_object_graph_v1.pkl`) each
define a curated vocabulary. A token counts as an **action** only if it (or its
POS-aware lemma, or a multi-word phrase it begins) is recognised by the action
graph, and as an **object** only if recognised by the object graph. Words are
lemmatised first (`washing`→`wash`), so morphology no longer fragments matches,
and stop-words / filler never enter either set because they are not in the
graphs. Recognised terms are normalised to their canonical form before scoring.

Scores are computed **per image and then averaged** (macro), with micro
(pooled-count) scores reported alongside.

## Pipeline

```
montage PNGs ──(optional) src/captioning.py──▶ predictions CSV (image_name, description)
                                                      │
human references (dl_description.csv) ────────────────┤
                                                      ▼
                              src/preprocess.Normalizer
                    (tokenize → POS lemmatize → graph-normalise →
                     canonical action set / object set / ordered action sequence)
                                                      ▼
        keyword F1 · BLEU/ROUGE/METEOR · BERTScore/embeddings · event-order · bootstrap
                                                      ▼
                          results/  (summary.csv, per-image CSV, plots)
```

## Project layout

```
src/
  config.py            paths + offline cache wiring
  data.py              load references, predictions, synonym graphs (custom unpickler)
  preprocess.py        tokenize / lemmatize / graph-aware action+object extraction
  metrics_keyword.py   synonym-graph macro & micro F1 (per-image)
  metrics_text.py      BLEU, ROUGE-L, METEOR
  metrics_semantic.py  BERTScore + embedding cosine (Transformers, offline)
  reasoning.py         event-ordering LCS ratio + Kendall's tau
  significance.py      bootstrap CIs + paired bootstrap test
  evaluate.py          orchestrates all metrics per model
  visualize.py         grouped metric bars + per-image heatmap
  captioning.py        optional vision-LLM API captioning (OpenAI / Anthropic)
run_evaluation.py                  driver → writes results/
VisSeqBench_original_notebook.ipynb  legacy prototype (superseded by run_evaluation.py)
requirements.txt
README.md
```

## Setup

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# One-time: download NLTK data and the transformer weights used by the
# semantic metrics (requires network the first time; cached under .cache/).
python - <<'PY'
import nltk
for p in ["punkt","punkt_tab","wordnet","omw-1.4",
          "averaged_perceptron_tagger","averaged_perceptron_tagger_eng","stopwords"]:
    nltk.download(p)
from sentence_transformers import SentenceTransformer; SentenceTransformer("all-MiniLM-L6-v2")
from transformers import AutoModel, AutoTokenizer
AutoTokenizer.from_pretrained("roberta-large"); AutoModel.from_pretrained("roberta-large")
PY
```

## Run

```bash
python run_evaluation.py              # full benchmark (incl. transformer metrics)
python run_evaluation.py --no-semantic # fast: skip BERTScore / embeddings
```

Outputs land in `results/`: `summary.csv`, `per_image_scores.csv`,
`significance.csv`, `metric_bars.png`, `per_image_action_f1.png`.

## Data not tracked in git

These paths are listed in `.gitignore` to keep the repo small. **Evaluation
does not need them** — `python run_evaluation.py` runs on the tracked CSVs and
pickle graphs alone.

| Path | Why it is ignored | Needed for |
|------|-------------------|------------|
| `reduced images/` | ~60 MB of montage PNGs | Optional: `src/captioning.py` (regenerate model captions) |
| `*.numbers` | Apple Numbers exports; not read by the code | Nothing — use the CSVs instead |
| `.venv/`, `.cache/` | Local env and downloaded model weights | Setup only (recreated after clone) |

**After cloning**, you can run the benchmark immediately. To regenerate captions
or add a new model, place montage PNGs in `reduced images/` locally (or point
`caption_folder(...)` at another directory), then write a predictions CSV with
columns `image_name,description`.

For DeepSeek (or any extra model), export predictions to CSV and register the
path in `MODEL_PREDICTION_CSVS` in `src/config.py`.

### Regenerating predictions (optional, end-to-end)

```python
from pathlib import Path
from src.captioning import caption_folder

# Requires montage PNGs on disk (e.g. restored to reduced images/ locally).
caption_folder(Path("reduced images"), Path("chatgpt.csv"),
               provider="openai", model="gpt-4.1")   # needs OPENAI_API_KEY
```

## Results (12 evaluated montages)

| Metric | ChatGPT-4.1 | Claude-3.7-Sonnet |
|--------|:-----------:|:-----------------:|
| Action F1 (macro) | 0.296 | **0.346** |
| Object F1 (macro) | **0.394** | 0.311 |
| METEOR | 0.289 | **0.298** |
| ROUGE-L | 0.165 | **0.200** |
| Event-order LCS ratio | 0.354 | **0.399** |
| Kendall's τ | 0.198 | **0.214** |
| BERTScore F1 | 0.843 | **0.864** |
| Embedding cosine | 0.664 | **0.698** |

**Takeaways.** Claude describes *actions* and *event ordering* more faithfully
and is consistently better on semantic similarity (BERTScore difference is
significant, paired bootstrap *p* < 0.001). ChatGPT reports *objects* more
completely (object-F1 difference significant, *p* ≈ 0.004). Differences on the
surface metrics (METEOR, ROUGE-L) are within bootstrap noise at this sample
size. See `results/significance.csv` for the full paired comparison.

## Notes & limitations

- Only the 12 montages with model captions are scored; `dl_description.csv`
  holds 448 references. Caption more images (via `src/captioning.py`) to scale.
- DeepSeek outputs were kept locally as `deepseek.numbers` (gitignored); export
  to a CSV with the `image_name,description` schema and add it to
  `MODEL_PREDICTION_CSVS` to include it.
- BERTScore uses `roberta-large`; pooler weights are randomly initialised
  (expected — BERTScore uses hidden states, not the pooler), hence the harmless
  HuggingFace warning.
