"""Compare LLM ratings with the lexicon baselines against MERGE labels.

Usage:  python src/compare_llm_lexicons.py --model MODEL [--variant Complete]

Needs results/merge_<variant>_lexicon_scores.csv (from lexicon_baselines.py)
and results/llm/<variant>_<model>.jsonl (from llm_vad.py).
Writes results/merge_<variant>_llm_vs_lexicons.csv and ..._all_scores.csv.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr

ROOT = Path(__file__).resolve().parent.parent
QUAD = {(True, True): "Q1", (False, True): "Q2", (False, False): "Q3", (True, False): "Q4"}


def boot_ci(x, y, n=2000, seed=0):
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(x), size=(n, len(x)))
    rs = [pearsonr(x[i], y[i])[0] for i in idx]
    return np.percentile(rs, [2.5, 97.5])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--variant", default="Complete")
    args = ap.parse_args()
    low = args.variant.lower()

    lex = pd.read_csv(ROOT / "results" / f"merge_{low}_lexicon_scores.csv")
    recs = {}
    for line in (ROOT / "results" / "llm" / f"{low}_{args.model}.jsonl").read_text().splitlines():
        r = json.loads(line)
        recs[r["Song"]] = r
    llm = pd.DataFrame([r for r in recs.values() if "error" not in r])
    llm = llm.rename(columns={k: f"llm_{k}" for k in ("valence", "arousal", "dominance")})
    df = lex.merge(llm[["Song", "llm_valence", "llm_arousal", "llm_dominance"]], on="Song")
    print(f"{len(lex)} songs with lexicon scores, {len(df)} also rated by {args.model} "
          f"({sum('error' in r for r in recs.values())} LLM errors)\n")
    df.to_csv(ROOT / "results" / f"merge_{low}_all_scores.csv", index=False)

    # (label, column, target, natural cut point)
    rows = [
        ("AFINN", "afinn_matched_mean", "merge_valence", 0),
        ("VADER", "vader_line_mean", "merge_valence", 0),
        ("NRC-VAD", "nrc_valence", "merge_valence", 0),
        ("LLM", "llm_valence", "merge_valence", 5),
        ("NRC-VAD", "nrc_arousal", "merge_arousal", 0),
        ("LLM", "llm_arousal", "merge_arousal", 5),
    ]
    out = []
    for name, col, target, cut in rows:
        x, y = df[col].to_numpy(), df[target].to_numpy()
        lo, hi = boot_ci(x, y)
        truth = df["Quadrant"].isin(["Q1", "Q4"] if target == "merge_valence" else ["Q1", "Q2"])
        out.append({
            "tool": name, "target": target.replace("merge_", ""),
            "pearson_r": pearsonr(x, y)[0], "ci_low": lo, "ci_high": hi,
            "spearman_rho": spearmanr(x, y)[0],
            "acc_natural_cut": ((df[col] > cut) == truth).mean(),
            "acc_median_cut": ((df[col] > df[col].median()) == truth).mean(),
        })
    out = pd.DataFrame(out)
    out.to_csv(ROOT / "results" / f"merge_{low}_llm_vs_lexicons.csv", index=False)
    pd.set_option("display.width", 200, "display.float_format", "{:.3f}".format)
    print(out.to_string(index=False))

    def quad_acc(v, a, vc, ac):
        pred = [QUAD[(bool(p), bool(q))] for p, q in zip(df[v] > vc, df[a] > ac)]
        return pred, (np.array(pred) == df["Quadrant"].to_numpy()).mean()

    print("\nFour-quadrant accuracy (chance ~0.25)")
    for name, v, a, cut in [("NRC-VAD", "nrc_valence", "nrc_arousal", 0), ("LLM", "llm_valence", "llm_arousal", 5)]:
        _, nat = quad_acc(v, a, cut, cut)
        pred, med = quad_acc(v, a, df[v].median(), df[a].median())
        print(f"  {name:8s} natural cut {nat:.3f}   median cut {med:.3f}")
        if name == "LLM":
            p_nat, _ = quad_acc(v, a, cut, cut)
            print("\nLLM confusion, natural cut at 5 (rows = MERGE quadrant, columns = LLM)")
            print(pd.crosstab(df["Quadrant"], pd.Series(p_nat, name="LLM")).to_string())

    print("\nMean LLM rating (1-9) by MERGE quadrant")
    print(df.groupby("Quadrant")[["llm_valence", "llm_arousal", "llm_dominance"]].mean().to_string())

    print("\nAgreement between tools (Pearson r)")
    cols = ["afinn_matched_mean", "vader_line_mean", "nrc_valence", "llm_valence", "nrc_arousal", "llm_arousal",
            "nrc_dominance", "llm_dominance"]
    print(df[cols].corr().loc[["llm_valence", "llm_arousal", "llm_dominance"]].to_string())


if __name__ == "__main__":
    main()
