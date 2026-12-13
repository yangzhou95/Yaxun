"""Track 1a/1b: how well do linear probes on frozen Qwen hidden states read lyric emotion (MERGE)?

Usage:  python src/qwen_probe.py [--models qwen25-0.5b qwen3-8b]
Reads cached embeddings (run src/qwen_embed.py first); needs no GPU and no API.

Design (frozen in Claude.txt CL-025):
  - outer 5-fold GroupKFold by artist; songs with identical lyrics share a group
  - inside each training fold: StandardScaler + RidgeCV, layer chosen by the fold's leave-one-out score
  - pooled out-of-fold Pearson r with a song-level bootstrap interval
  - like-for-like references on the same folds: Ridge on lexicon features and on GPT-5.5 V/A/D
    (the raw zero-shot correlations of those scores are reported next to them)
  - sensitivity: last-token pooling, truncated vs untruncated songs
Outputs (in --output-dir, default results/):
  qwen_merge_probe.csv         one row per method x dimension (pooled out-of-fold r and interval)
  qwen_merge_layers.csv        descriptive per-layer curve (out-of-fold r of a fixed-layer probe)
  qwen_merge_oof.csv           out-of-fold predictions per song, for audit and for later scripts
Note: MERGE labels come from AllMusic editorial mood tags for the song as a whole, not from the lyrics
alone, so a probe measures agreement with whole-song editorial emotion.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import qwen_common as qc

DIMS = {"valence": "merge_valence", "arousal": "merge_arousal"}
LEXICON = ["afinn_matched_mean", "vader_line_mean", "nrc_valence", "nrc_arousal", "nrc_dominance"]
GPT = ["llm_valence", "llm_arousal", "llm_dominance"]
RAW = {"valence": {"AFINN (raw score)": "afinn_matched_mean", "VADER (raw score)": "vader_line_mean",
                   "NRC-VAD (raw score)": "nrc_valence", "GPT-5.5 zero-shot (raw score)": "llm_valence"},
       "arousal": {"NRC-VAD (raw score)": "nrc_arousal", "GPT-5.5 zero-shot (raw score)": "llm_arousal"}}
FOLDS, BOOT = 5, 2000


def outer_folds(groups, seed=0):
    return list(GroupKFold(FOLDS, shuffle=True, random_state=seed).split(np.zeros(len(groups)), groups=groups))


def r_with_ci(pred, y, rng):
    r = np.corrcoef(pred, y)[0, 1]
    idx = rng.integers(0, len(y), (BOOT, len(y)))
    boot = [np.corrcoef(pred[i], y[i])[0, 1] for i in idx]
    return r, *np.percentile(boot, [2.5, 97.5])


def oof_nested(E, y, folds):
    """Out-of-fold predictions with the layer chosen inside each training fold. E: [n, L, d]."""
    pred, chosen = np.full(len(y), np.nan), []
    for tr, te in folds:
        l, probe = qc.fit_best_layer(E[tr], y[tr])
        pred[te] = probe.predict(E[te, l])
        chosen.append(l)
    return pred, chosen


def oof_fixed(X, y, folds):
    pred = np.full(len(y), np.nan)
    for tr, te in folds:
        pred[te] = qc.make_probe().fit(X[tr], y[tr]).predict(X[te])
    return pred


def oof_small(X, y, folds):
    """Supervised calibration of a handful of scores (lexicon or GPT features)."""
    pred = np.full(len(y), np.nan)
    for tr, te in folds:
        pred[te] = make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-3, 3, 13))).fit(X[tr], y[tr]).predict(X[te])
    return pred


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--models", nargs="+", default=list(qc.MODELS), choices=list(qc.MODELS))
    ap.add_argument("--output-dir", type=Path, default=qc.ROOT / "results")
    args = ap.parse_args()
    rng = np.random.default_rng(0)

    df = qc.load_merge()
    groups = qc.merge_groups(df)
    folds = outer_folds(groups)
    texts = df["lines"].map(lambda l: qc.norm_text(" ".join(l)))
    print(f"MERGE: {len(df)} songs, {df.Artist.nunique()} artists, {len(set(groups))} CV groups, "
          f"{int(texts.duplicated(keep=False).sum())} songs share identical lyrics with another song")
    for tr, te in folds:
        assert not set(groups[tr]) & set(groups[te])

    rows, layer_rows, oof = [], [], df[["Song"]].copy()
    for dim, col in DIMS.items():
        y = df[col].to_numpy(float)
        oof[f"y_{dim}"] = y

        def add(method, pred, kind, extra=None):
            r, lo, hi = r_with_ci(pred, y, rng)
            rows.append({"dimension": dim, "method": method, "kind": kind, "pearson_r": r, "ci_low": lo, "ci_high": hi, **(extra or {})})

        for name, c in RAW[dim].items():
            add(name, df[c].to_numpy(float), "zero-shot score, no training")
        add("Lexicon features, Ridge", oof_small(df[LEXICON].to_numpy(float), y, folds), "trained on MERGE folds")
        add("GPT-5.5 V/A/D, Ridge", oof_small(df[GPT].to_numpy(float), y, folds), "trained on MERGE folds")
        oof[f"gpt_ridge_{dim}"] = oof_small(df[GPT].to_numpy(float), y, folds)

        for tag in args.models:
            z = qc.load_embeddings(tag, "merge")
            assert list(z["ids"]) == list(df.Song.astype(str))
            pred, chosen = oof_nested(z["mean"], y, folds)
            add(f"{tag} probe (mean pooling)", pred, "trained on MERGE folds", {"layers_chosen": " ".join(str(z["layers"][l]) for l in chosen)})
            oof[f"{tag}_{dim}"] = pred
            pred_last, chosen_last = oof_nested(z["last"], y, folds)
            add(f"{tag} probe (last-token pooling)", pred_last, "trained on MERGE folds, sensitivity",
                {"layers_chosen": " ".join(str(z["layers"][l]) for l in chosen_last)})
            t = z["truncated"]
            for label, mask in [("songs cut at 1024 tokens", t), ("songs not cut", ~t)]:
                rows.append({"dimension": dim, "method": f"{tag} probe (mean pooling), {label}", "kind": "subset of the row above",
                             "pearson_r": np.corrcoef(pred[mask], y[mask])[0, 1], "n": int(mask.sum())})
            for i, l in enumerate(z["layers"]):
                layer_rows.append({"model": tag, "dimension": dim, "layer": int(l),
                                   "pearson_r": np.corrcoef(oof_fixed(z["mean"][:, i], y, folds), y)[0, 1]})

    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    res, lay = pd.DataFrame(rows), pd.DataFrame(layer_rows)
    res.to_csv(out / "qwen_merge_probe.csv", index=False, float_format="%.4f")
    lay.to_csv(out / "qwen_merge_layers.csv", index=False, float_format="%.4f")
    oof.to_csv(out / "qwen_merge_oof.csv", index=False, float_format="%.5f")
    pd.set_option("display.width", 220, "display.max_colwidth", 60)
    print(res.round(3).fillna("").to_string(index=False))
    print("\nPer-layer out-of-fold r (descriptive; the rows above choose the layer inside each training fold):")
    print(lay.pivot_table(index="layer", columns=["model", "dimension"], values="pearson_r").round(3).to_string())


if __name__ == "__main__":
    main()
