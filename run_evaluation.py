#!/usr/bin/env python
"""VisSeqBench driver: evaluate every configured model and write results to ``results/``.

Usage::

    python run_evaluation.py                # full run (incl. transformer metrics)
    python run_evaluation.py --no-semantic  # skip BERTScore / embeddings (fast)

Outputs (in ``results/``):
    summary.csv              one row per model, all headline metrics
    per_image_scores.csv     every metric for every (model, image)
    significance.csv         paired-bootstrap comparison between the top 2 models
    metric_bars.png          grouped bar chart of headline metrics
    per_image_action_f1.png  per-image action-F1 heatmap
"""

from __future__ import annotations

import argparse
import itertools

import pandas as pd

from src import config, evaluate
from src.significance import bootstrap_ci, paired_bootstrap
from src.visualize import plot_metric_bars, plot_per_image_heatmap


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--no-semantic", action="store_true",
                        help="Skip transformer metrics (BERTScore + embeddings).")
    args = parser.parse_args()

    config.RESULTS_DIR.mkdir(exist_ok=True)
    print("Running evaluation (semantic metrics: %s)..." % (not args.no_semantic))

    results = evaluate.run_all(semantic=not args.no_semantic)
    if not results:
        raise SystemExit("No model prediction CSVs found. Check src/config.py.")

    # 1) Summary table.
    summary = evaluate.summary_table(results)
    summary_path = config.RESULTS_DIR / "summary.csv"
    summary.to_csv(summary_path)
    print("\n=== Summary ===")
    print(summary.to_string())

    # 2) Per-image long-format scores.
    rows = []
    for model, ev in results.items():
        for img, scores in ev.per_image.items():
            row = {"model": model, "image": img}
            row.update(scores)
            rows.append(row)
    per_image_df = pd.DataFrame(rows)
    per_image_df.to_csv(config.RESULTS_DIR / "per_image_scores.csv", index=False)

    # 3) Bootstrap 95% CIs for action F1 per model.
    print("\n=== Action-F1 95% bootstrap CI (per image) ===")
    for model, ev in results.items():
        vals = [s.get("action_f1") for s in ev.per_image.values() if "action_f1" in s]
        mean, lo, hi = bootstrap_ci(vals)
        print(f"  {model:>22}: {mean:.3f}  [{lo:.3f}, {hi:.3f}]")

    # 4) Pairwise significance between models on the key metrics.
    sig_rows = []
    for a, b in itertools.combinations(results.keys(), 2):
        for metric in ("action_f1", "object_f1", "meteor", "lcs_ratio",
                       "bertscore_f1", "embed_cosine"):
            sa = {i: s[metric] for i, s in results[a].per_image.items() if metric in s}
            sb = {i: s[metric] for i, s in results[b].per_image.items() if metric in s}
            if not sa or not sb:
                continue
            res = paired_bootstrap(sa, sb)
            sig_rows.append({
                "model_a": a, "model_b": b, "metric": metric,
                "mean_diff_a_minus_b": round(res["mean_diff"], 4),
                "p_value": round(res["p_value"], 4), "n_images": res["n"],
            })
    if sig_rows:
        sig_df = pd.DataFrame(sig_rows)
        sig_df.to_csv(config.RESULTS_DIR / "significance.csv", index=False)
        print("\n=== Paired bootstrap (A - B) ===")
        print(sig_df.to_string(index=False))

    # 5) Plots.
    plot_metric_bars(results, config.RESULTS_DIR / "metric_bars.png")
    plot_per_image_heatmap(results, "action_f1", config.RESULTS_DIR / "per_image_action_f1.png")
    print("\nWrote results + plots to %s" % config.RESULTS_DIR)


if __name__ == "__main__":
    main()
