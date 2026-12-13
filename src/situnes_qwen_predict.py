"""Track 2: do Qwen-derived lyric features help predict mood after listening on SiTunes?

Usage:  python src/situnes_qwen_predict.py [--models qwen25-0.5b qwen3-8b]
Reads cached embeddings (src/qwen_embed.py), the committed song scores and the SiTunes records.
No GPU, no API. Specification frozen in Claude.txt CL-025; this is exploratory validation, because a
pilot of a similar recipe was seen before the specification was written.

Cohort, folds and baseline are those of situnes_predict.py (F1 = mood before + audio valence/energy).
Feature sets
  Q1  F1 + Qwen probe valence + probe arousal. The probes are trained on MERGE only (layer chosen by
      MERGE leave-one-out score); MERGE songs that match a SiTunes title and artist are left out.
  Q2  F1 + 8 principal components of the valence-layer embedding, PCA fitted on the training songs
      of each fold.
Primary: Qwen2.5-0.5B, held-out songs, Ridge alpha=1. Secondary: held-out listeners, in-fold tuned
alpha, the larger model.
Uncertainty: two-way cluster bootstrap (listeners and songs resampled with replacement) of the paired
gain in R2 on the seed-0 out-of-fold predictions. The bootstrap resamples fixed predictions, so it reflects
which listeners and songs are scored, not refitting variability; multiplying the two sets of weights is
conservative. Negative control: Qwen features permuted across songs. That permutation also breaks the link
between lyric features and audio, and the many uncorrected tests support no inference; it is a sanity check.
Gate for interpreting a SiTunes model: mean gain >= 0.01 on held-out songs and the 97.5% interval
excludes zero (two primary outcomes).
Output: <output-dir>/situnes_qwen_predict.csv (default results/)
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.linear_model import RidgeCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import qwen_common as qc
import situnes_predict as sp

N_PCS, BOOT, PERMS, GATE = 8, 2000, 200, 0.01
BASE = "F1 mood+audio"


def tuned_model():
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), RidgeCV(alphas=np.logspace(-2, 4, 13)))


def song_probe_scores(tag, merge, songs):
    """MERGE-trained probe scores for the SiTunes songs, plus the valence-layer embedding."""
    zm, zs = qc.load_embeddings(tag, "merge"), qc.load_embeddings(tag, "situnes")
    assert list(zm["ids"]) == list(merge.Song.astype(str)) and list(zs["ids"]) == list(songs.item_id.astype(str))
    key = lambda title, artist: qc.norm_text(title) + "|" + qc.norm_text(artist)
    in_situnes = {key(t, a) for t, a in zip(songs.music, songs.singer)}
    keep = np.array([key(t, a) not in in_situnes for t, a in zip(merge.Title, merge.Artist)])
    out, info = pd.DataFrame({"item_id": songs.item_id}), {"merge_songs_excluded_as_overlap": int((~keep).sum())}
    for dim, col in [("valence", "merge_valence"), ("arousal", "merge_arousal")]:
        l, probe = qc.fit_best_layer(zm["mean"][keep], merge[col].to_numpy(float)[keep])
        out[f"qwen_{dim}"] = probe.predict(zs["mean"][:, l])
        info[f"{dim}_layer"] = int(zm["layers"][l])
        if dim == "valence":
            emb = zs["mean"][:, l]
    return out, emb, info


def oof(df, y, fold, base_cols, song_feats=None, emb=None, make=sp.make_model):
    """Out-of-fold predictions. song_feats: [records, k] fixed extra columns. emb: [records, d] embedding
    per record; its principal components are fitted on the training songs of each fold."""
    Xb = df[base_cols].to_numpy(float)
    pred = np.full(len(y), np.nan)
    items = df["item_id"].to_numpy()
    for k in np.unique(fold):
        te = fold == k
        parts = [Xb]
        if song_feats is not None:
            parts.append(song_feats)
        if emb is not None:
            _, first = np.unique(items[~te], return_index=True)          # one row per training song
            reducer = make_pipeline(StandardScaler(), PCA(N_PCS, random_state=0)).fit(emb[~te][first])
            parts.append(reducer.transform(emb))
        X = np.hstack(parts)
        pred[te] = make().fit(X[~te], y[~te]).predict(X[te])
    return pred


def r2w(y, p, w):
    return 1 - (w * (y - p) ** 2).sum() / (w * (y - np.average(y, weights=w)) ** 2).sum()


def bootstrap_gain(df, y, p_new, p_base, rng):
    """Two-way cluster bootstrap of R2(new) - R2(base): listeners and songs resampled with replacement."""
    u, ui = np.unique(df["user_id"], return_inverse=True)
    s, si = np.unique(df["item_id"], return_inverse=True)
    gains = []
    for _ in range(BOOT):
        w = (np.bincount(rng.integers(0, len(u), len(u)), minlength=len(u))[ui]
             * np.bincount(rng.integers(0, len(s), len(s)), minlength=len(s))[si]).astype(float)
        if w.sum() > 0:
            gains.append(r2w(y, p_new, w) - r2w(y, p_base, w))
    return np.percentile(gains, [2.5, 97.5, 1.25, 98.75])


def run_model(tag, df, merge, songs):
    rng = np.random.default_rng(0)                 # seeded per model, so rows do not depend on which models are run
    scores, emb_song, info = song_probe_scores(tag, merge, songs)
    row_of = {i: k for k, i in enumerate(scores.item_id)}
    idx = df["item_id"].map(row_of).to_numpy()
    probe_rec = scores[["qwen_valence", "qwen_arousal"]].to_numpy()[idx]
    emb_rec = emb_song[idx]
    print(f"\n=== {tag}: {info} ===")
    print("song level: r(probe valence, GPT valence) = %.2f, r(probe arousal, GPT arousal) = %.2f, r(probe valence, audio valence) = %.2f" % (
        np.corrcoef(scores.qwen_valence, songs.llm_valence)[0, 1], np.corrcoef(scores.qwen_arousal, songs.llm_arousal)[0, 1],
        np.corrcoef(scores.qwen_valence, songs.audio_valence)[0, 1]))
    sets = {"Q1 +Qwen probe V/A": dict(song_feats=probe_rec), f"Q2 +Qwen {N_PCS} PCs (in-fold)": dict(emb=emb_rec)}
    rows = []
    for split, gcol in sp.SPLITS.items():
        folds = [sp.fold_ids(df[gcol].to_numpy(), s) for s in range(sp.SEEDS)]
        for f in folds:
            sp.check_no_leak(f, df[gcol])
        for target, (post, pre) in sp.TARGETS.items():
            y, base_cols = df[post].to_numpy(float), [pre] + sp.AUDIO
            for penalty, make in [("alpha=1", sp.make_model), ("alpha tuned in fold", tuned_model)]:
                seeds = folds if penalty == "alpha=1" else folds[:5]         # the tuned variant is a sensitivity check
                base = [oof(df, y, f, base_cols, make=make) for f in seeds]
                r2_base = np.array([sp.r2_score(y, p) for p in base])
                rows.append({"model": tag, "held_out": split, "target": target, "ridge": penalty, "features": BASE,
                             "r2_seed0": r2_base[0], "r2_mean": r2_base.mean(), "shuffles": len(seeds)})
                for name, kw in sets.items():
                    preds = [oof(df, y, f, base_cols, make=make, **kw) for f in seeds]
                    gain = np.array([sp.r2_score(y, p) for p in preds]) - r2_base
                    row = {"model": tag, "held_out": split, "target": target, "ridge": penalty, "features": name,
                           "r2_seed0": sp.r2_score(y, preds[0]), "r2_mean": r2_base.mean() + gain.mean(), "shuffles": len(seeds),
                           "gain_seed0": gain[0], "gain_mean": gain.mean(), "gain_min": gain.min(), "gain_max": gain.max(),
                           "share_shuffles_gain_positive": float((gain > 0).mean())}
                    if penalty == "alpha=1":
                        lo95, hi95, lo975, hi975 = bootstrap_gain(df, y, preds[0], base[0], rng)
                        null = []
                        for _ in range(PERMS):                                 # negative control: features moved to other songs
                            perm = rng.permutation(len(scores))[idx]
                            kwp = {k: (scores[["qwen_valence", "qwen_arousal"]].to_numpy() if k == "song_feats" else emb_song)[perm] for k in kw}
                            null.append(sp.r2_score(y, oof(df, y, seeds[0], base_cols, make=make, **kwp)) - r2_base[0])
                        null = np.array(null)
                        row.update({"boot_gain_ci95_low": lo95, "boot_gain_ci95_high": hi95, "boot_gain_ci975_low": lo975,
                                    "boot_gain_ci975_high": hi975, "permuted_gain_mean": null.mean(), "permuted_gain_p95": np.percentile(null, 95),
                                    "permutation_p": float((1 + (null >= gain[0]).sum()) / (1 + PERMS)),
                                    "passes_gate": bool(split == "new songs" and gain.mean() >= GATE and lo975 > 0)})
                    rows.append(row)
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--models", nargs="+", default=list(qc.MODELS), choices=list(qc.MODELS))
    ap.add_argument("--output-dir", type=Path, default=qc.ROOT / "results")
    args = ap.parse_args()
    merge, songs = qc.load_merge(), qc.load_situnes_songs()
    df = sp.load(qc.ROOT / "results" / "situnes_song_scores.csv", qc.ROOT / "data" / "situnes")
    print(f"{len(df)} field records, {df.user_id.nunique()} listeners, {df.item_id.nunique()} songs")
    rows = [r for tag in args.models for r in run_model(tag, df, merge, songs)]
    out = pd.DataFrame(rows)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.output_dir / "situnes_qwen_predict.csv", index=False, float_format="%.5f")
    pd.set_option("display.width", 250, "display.max_columns", 30)
    show = ["model", "held_out", "target", "features", "r2_mean", "gain_mean", "gain_min", "gain_max", "boot_gain_ci975_low",
            "boot_gain_ci975_high", "permuted_gain_p95", "permutation_p", "passes_gate"]
    print("\nRidge alpha=1 (primary):")
    print(out[out.ridge == "alpha=1"][show].round(4).fillna("").to_string(index=False))
    print("\nSensitivity, alpha tuned inside each training fold (5 shuffles):")
    print(out[out.ridge != "alpha=1"][["model", "held_out", "target", "features", "r2_mean", "gain_mean", "gain_min", "gain_max"]].round(4).fillna("").to_string(index=False))
    print(f"\nGate: held-out songs, mean gain >= {GATE} and the 97.5% bootstrap interval above zero.")


if __name__ == "__main__":
    main()
