"""How stable are the LLM ratings across repeated runs and a reworded prompt?

First create the repeat runs on a fixed 240-song sample (60 per quadrant):
    python src/llm_vad.py --model MODEL --limit 240 --tag rep2
    python src/llm_vad.py --model MODEL --limit 240 --tag rep3
    python src/llm_vad.py --model MODEL --limit 240 --tag promptv2 --prompt v2
Then:
    python src/llm_stability.py --model MODEL
Output: results/llm_stability.csv
"""
import argparse
import json
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DIMS = ["valence", "arousal", "dominance"]


def load(model, tag):
    f = ROOT / "results" / "llm" / f"complete_{model}{'_' + tag if tag else ''}.jsonl"
    recs = {}
    for line in f.read_text().splitlines():
        r = json.loads(line)
        if "error" not in r:
            recs[r["Song"]] = r
    return pd.DataFrame(recs.values()).set_index("Song")[DIMS]


def icc_a1(x):
    """ICC(A,1): two-way, absolute agreement, single rating. x is songs x runs."""
    n, k = x.shape
    grand = x.mean()
    msr = k * ((x.mean(1) - grand) ** 2).sum() / (n - 1)
    msc = n * ((x.mean(0) - grand) ** 2).sum() / (k - 1)
    mse = ((x - x.mean(1, keepdims=True) - x.mean(0, keepdims=True) + grand) ** 2).sum() / ((n - 1) * (k - 1))
    return (msr - mse) / (msr + (k - 1) * mse + k * (msc - mse) / n)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="gpt-5.5-2026-04-23")
    args = ap.parse_args()
    pd.set_option("display.width", 200, "display.float_format", "{:.3f}".format)

    runs = {"run1": load(args.model, ""), "run2": load(args.model, "rep2"), "run3": load(args.model, "rep3"),
            "prompt_v2": load(args.model, "promptv2")}
    songs = sorted(set.intersection(*(set(r.index) for r in runs.values())))
    runs = {k: v.loc[songs] for k, v in runs.items()}
    labels = pd.read_csv(ROOT / "results" / "merge_complete_all_scores.csv").set_index("Song").loc[songs]
    print(f"{len(songs)} songs rated in all four runs; quadrants: {labels['Quadrant'].value_counts().sort_index().to_dict()}\n")

    rows = []
    same = ["run1", "run2", "run3"]
    for d in DIMS:
        x = np.column_stack([runs[k][d] for k in same])
        pair_r = [np.corrcoef(runs[a][d], runs[b][d])[0, 1] for a, b in combinations(same, 2)]
        pair_mad = [(runs[a][d] - runs[b][d]).abs().mean() for a, b in combinations(same, 2)]
        v2 = runs["prompt_v2"][d]
        rows.append({
            "dimension": d,
            "same_prompt_r (mean of 3 pairs)": np.mean(pair_r),
            "same_prompt_ICC": icc_a1(x),
            "same_prompt_mean_abs_diff": np.mean(pair_mad),
            "same_prompt_within_0.5": np.mean([((runs[a][d] - runs[b][d]).abs() <= 0.5).mean() for a, b in combinations(same, 2)]),
            "reworded_r (vs run1)": np.corrcoef(runs["run1"][d], v2)[0, 1],
            "reworded_ICC (vs run1)": icc_a1(np.column_stack([runs["run1"][d], v2])),
            "reworded_mean_abs_diff": (runs["run1"][d] - v2).abs().mean(),
            "reworded_mean_shift (v2 - v1)": (v2 - runs["run1"][d]).mean(),
        })
    out = pd.DataFrame(rows).set_index("dimension")
    out.to_csv(ROOT / "results" / "llm_stability.csv")
    print(out.T.to_string())

    print("\nDoes the choice of run or prompt change the validity figures? Pearson r with MERGE labels on this sample:")
    val = pd.DataFrame({k: {"valence": np.corrcoef(v["valence"], labels["merge_valence"])[0, 1],
                            "arousal": np.corrcoef(v["arousal"], labels["merge_arousal"])[0, 1]} for k, v in runs.items()})
    avg = sum(runs[k] for k in same) / 3
    val["mean of 3 runs"] = [np.corrcoef(avg["valence"], labels["merge_valence"])[0, 1], np.corrcoef(avg["arousal"], labels["merge_arousal"])[0, 1]]
    print(val.to_string())

    quad = lambda r: np.select([(r.valence > 5) & (r.arousal > 5), (r.valence <= 5) & (r.arousal > 5), (r.valence <= 5) & (r.arousal <= 5)],
                               ["Q1", "Q2", "Q3"], "Q4")
    q = {k: quad(v) for k, v in runs.items()}
    print("\nFour-quadrant decision (cut at 5): same quadrant in all three same-prompt runs for "
          f"{np.mean((q['run1'] == q['run2']) & (q['run2'] == q['run3'])):.1%} of songs; "
          f"run1 vs reworded prompt agree for {np.mean(q['run1'] == q['prompt_v2']):.1%}")
    print("Accuracy against MERGE quadrant:", {k: round(float(np.mean(v == labels['Quadrant'].to_numpy())), 3) for k, v in q.items()})


if __name__ == "__main__":
    main()
