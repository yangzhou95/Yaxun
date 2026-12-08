"""SiTunes benchmark: how much do lyric features add when predicting mood after listening?

Usage:  python src/situnes_predict.py [--song-scores CSV] [--data-dir DIR] [--output-dir DIR]
Offline and free: reads data/situnes and results/situnes_song_scores.csv. It never calls an API
and never writes to the LLM rating caches.

Targets: valence and arousal reported after a song (field stages 2-3, songs with usable English lyrics).
Feature sets (specification CL-002/v2):
  F0  mood before listening, same dimension as the target
  F1  F0 + Spotify valence and energy                 <- the baseline every gain is measured against
  F2  F1 + lexicon lyric scores (AFINN, VADER, NRC-VAD valence/arousal/dominance)
  F3  F1 + LLM lyric scores (valence/arousal/dominance, read from the existing ratings)
  F4  F1 + lexicon + LLM
  X1  F1 + acousticness, tempo, loudness              <- extra-acoustic reference, reported separately
Model: ridge regression with fixed alpha = 1 (nothing is tuned). Median imputation and scaling are
fitted on the training fold only. Listener and song identities are never used as predictors.
Holding out: 5-fold GroupKFold by song (item_id) and by listener (user_id), repeated over SEEDS
shuffles. Every feature set uses the same records and the same folds, so gains over F1 are paired.
Songs must pass the English-lexicon coverage proxy (`english`) and, when the column is present,
the lyric-match audit (`lyric_match_valid`).
Three analyses per split and target (columns trained_on / evaluated_on):
  all field records -> all field records
  all field records -> random recommendations only   (the same predictions, scored on that subset)
  random recommendations only -> random recommendations only   (trained and cross-validated on that subset alone)
Outputs (in --output-dir):
  situnes_predict.csv        one row per split x target x analysis x feature set
  situnes_predict_folds.csv  fold membership and out-of-fold predictions for the first shuffle (seed 0);
                             the *_seed0 columns of situnes_predict.csv can be recomputed exactly from it
The spread over shuffles shows sensitivity to how folds were drawn. It is not an independent
estimate of uncertainty: every shuffle reuses the same records.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent.parent
FOLDS, SEEDS, ALPHA = 5, 20, 1.0
MIN_EVAL = 10  # fewer scored records than this gives NaN instead of an unstable metric
ALL, RANDOM = "all field records", "random recommendations only"
RANDOM_REC = ("Rand", "Random")  # rec_type values for random recommendations in stages 2 and 3

TARGETS = {"valence": ("emo_post_valence", "emo_pre_valence"), "arousal": ("emo_post_arousal", "emo_pre_arousal")}
SPLITS = {"new songs": "item_id", "new listeners": "user_id"}
AUDIO = ["audio_valence", "audio_energy"]
EXTRA_AUDIO = ["acousticness", "tempo", "loudness"]
LEXICON = ["afinn_matched_mean", "vader_line_mean", "nrc_valence", "nrc_arousal", "nrc_dominance"]
LLM = ["llm_valence", "llm_arousal", "llm_dominance"]
SONG_FEATURES = AUDIO + EXTRA_AUDIO + LEXICON + LLM
BASELINE = "F1 mood+audio"


def feature_sets(pre):
    return {"F0 mood before": [pre], BASELINE: [pre] + AUDIO, "F2 +lexicon lyrics": [pre] + AUDIO + LEXICON,
            "F3 +LLM lyrics": [pre] + AUDIO + LLM, "F4 +lexicon+LLM": [pre] + AUDIO + LEXICON + LLM,
            "X1 +extra acoustic": [pre] + AUDIO + EXTRA_AUDIO}


def strict_bool(col, name):
    """A flag column as booleans; missing values or anything other than True/False is an error."""
    if col.isna().any() or not col.isin([True, False]).all():
        raise ValueError(f"column {name!r} must contain only True/False")
    return col.astype(bool)


def load(song_scores, data_dir):
    """Field listening records joined to song features. One cohort for every model: complete on
    outcomes, mood before, ids and all song features."""
    songs = pd.read_csv(song_scores)
    if songs["item_id"].isna().any() or songs["item_id"].duplicated().any():
        raise ValueError("song score file must have exactly one non-missing item_id per song")
    keep = strict_bool(songs["english"], "english")
    if "lyric_match_valid" in songs:
        keep &= strict_bool(songs["lyric_match_valid"], "lyric_match_valid")
    else:
        print("WARNING: song scores have no lyric_match_valid column; wrong-song matches are not excluded")
    songs = songs[keep]
    field = pd.concat([pd.read_csv(Path(data_dir) / f"Stage{i}" / "interactions.csv").assign(stage=i) for i in (2, 3)], ignore_index=True)
    field["random_rec"] = field["rec_type"].isin(RANDOM_REC)
    df = field.merge(songs[["item_id"] + SONG_FEATURES], on="item_id", how="inner", validate="many_to_one")
    need = [c for pair in TARGETS.values() for c in pair] + ["user_id", "item_id"] + SONG_FEATURES
    return df.dropna(subset=need).reset_index(drop=True)


def make_model():
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), Ridge(alpha=ALPHA))


def fold_ids(groups, seed):
    """Fold number for every record; all records of a group share one fold."""
    n_groups = len(np.unique(groups))
    if n_groups < FOLDS:
        raise ValueError(f"need at least {FOLDS} groups to hold out, found {n_groups}")
    fold = np.full(len(groups), -1)
    for k, (_, te) in enumerate(GroupKFold(FOLDS, shuffle=True, random_state=seed).split(np.zeros(len(groups)), groups=groups)):
        fold[te] = k
    return fold


def check_no_leak(fold, groups):
    g = pd.Series(np.asarray(groups)).groupby(fold).agg(set)
    assert (fold >= 0).all(), "a record was never held out"
    for a in g.index:
        for b in g.index:
            assert a >= b or not (g[a] & g[b]), "a held-out group also appears in another fold"


def oof_predict(X, y, fold):
    pred = np.full(len(y), np.nan)
    for k in np.unique(fold):
        te = fold == k
        pred[te] = make_model().fit(X[~te], y[~te]).predict(X[te])
    return pred


def safe(metric, y, pred, mask):
    """Metric on the masked records, or NaN when there are too few to score."""
    return float(metric(y[mask], pred[mask])) if mask.sum() >= MIN_EVAL and np.ptp(y[mask]) > 0 else np.nan


def cross_validate(d, group_col, target):
    """Out-of-fold predictions for every feature set and shuffle, on the cohort `d`."""
    post, pre = TARGETS[target]
    y = d[post].to_numpy(float)
    folds = [fold_ids(d[group_col].to_numpy(), s) for s in range(SEEDS)]
    for f in folds:
        check_no_leak(f, d[group_col])
    preds = {name: [oof_predict(d[cols].to_numpy(float), y, f) for f in folds] for name, cols in feature_sets(pre).items()}
    return y, folds, preds


def summarise(y, folds, preds, mask, d, pre, labels):
    """One row per feature set for the records in `mask`."""
    stat = {n: {"r2": np.array([safe(r2_score, y, p, mask) for p in ps]), "mae": np.array([safe(mean_absolute_error, y, p, mask) for p in ps])}
            for n, ps in preds.items()}
    rows = []
    for name, ps in preds.items():
        in_fold = [mask & (folds[0] == k) for k in range(FOLDS)]
        r2_gain = stat[name]["r2"] - stat[BASELINE]["r2"]
        mae_gain = stat[BASELINE]["mae"] - stat[name]["mae"]  # positive = smaller error than F1
        rows.append({
            **labels, "features": name, "n_features": len(feature_sets(pre)[name]),
            "n_records": int(mask.sum()), "n_listeners": int(d.loc[mask, "user_id"].nunique()), "n_songs": int(d.loc[mask, "item_id"].nunique()),
            "r2_seed0": stat[name]["r2"][0], "mae_seed0": stat[name]["mae"][0],
            "r2_mean_over_shuffles": np.nanmean(stat[name]["r2"]), "r2_min": np.nanmin(stat[name]["r2"]), "r2_max": np.nanmax(stat[name]["r2"]),
            "mae_mean_over_shuffles": np.nanmean(stat[name]["mae"]),
            "r2_fold_sd_seed0": float(np.nanstd([safe(r2_score, y, ps[0], m) for m in in_fold], ddof=1)),
            "mae_fold_sd_seed0": float(np.nanstd([safe(mean_absolute_error, y, ps[0], m) for m in in_fold], ddof=1)),
            "smallest_fold_seed0": int(min(m.sum() for m in in_fold)),
            "r2_gain_vs_F1_seed0": r2_gain[0], "r2_gain_vs_F1_mean": np.nanmean(r2_gain), "r2_gain_min": np.nanmin(r2_gain), "r2_gain_max": np.nanmax(r2_gain),
            "share_shuffles_r2_gain_positive": float(np.mean(r2_gain > 0)),
            "mae_gain_vs_F1_seed0": mae_gain[0], "mae_gain_vs_F1_mean": np.nanmean(mae_gain),
            "r2_carry_forward": safe(r2_score, y, d[pre].to_numpy(float), mask),  # predicting "mood after = mood before"
            "model": f"ridge(alpha={ALPHA})", "folds": FOLDS, "shuffles": SEEDS,
        })
    return rows


def run(df):
    rows = []
    audit = df[["inter_id", "stage", "user_id", "item_id", "random_rec"]].copy()
    is_random = df["random_rec"].to_numpy()
    rand = df[is_random].reset_index(drop=True)
    for split, group_col in SPLITS.items():
        for target, (post, pre) in TARGETS.items():
            audit[f"y[{target}]"] = df[post]
            labels = {"held_out": split, "target": target}
            # trained and cross-validated on all field records
            y, folds, preds = cross_validate(df, group_col, target)
            audit[f"fold[{split}|trained on all]"] = folds[0]
            for name, ps in preds.items():
                audit[f"pred[{split}|{target}|trained on all|{name}]"] = ps[0]
            rows += summarise(y, folds, preds, np.ones(len(df), bool), df, pre,
                              {**labels, "trained_on": ALL, "evaluated_on": ALL})
            rows += summarise(y, folds, preds, is_random, df, pre, {**labels, "trained_on": ALL, "evaluated_on": RANDOM})
            # trained and cross-validated on random recommendations alone
            y, folds, preds = cross_validate(rand, group_col, target)
            audit.loc[is_random, f"fold[{split}|trained on random]"] = folds[0]
            for name, ps in preds.items():
                audit.loc[is_random, f"pred[{split}|{target}|trained on random|{name}]"] = ps[0]
            rows += summarise(y, folds, preds, np.ones(len(rand), bool), rand, pre, {**labels, "trained_on": RANDOM, "evaluated_on": RANDOM})
    return pd.DataFrame(rows), audit


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--song-scores", type=Path, default=ROOT / "results" / "situnes_song_scores.csv")
    ap.add_argument("--data-dir", type=Path, default=ROOT / "data" / "situnes")
    ap.add_argument("--output-dir", type=Path, default=ROOT / "results")
    args = ap.parse_args()
    pd.set_option("display.width", 220, "display.float_format", "{:.4f}".format)

    df = load(args.song_scores, args.data_dir)
    print(f"{len(df)} field records, {df.user_id.nunique()} listeners, {df.item_id.nunique()} songs; "
          f"{int(df.random_rec.sum())} records are random recommendations")
    out, audit = run(df)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.output_dir / "situnes_predict.csv", index=False, float_format="%.6f")
    audit.to_csv(args.output_dir / "situnes_predict_folds.csv", index=False, float_format="%.6f")

    show = ["features", "r2_seed0", "r2_mean_over_shuffles", "r2_fold_sd_seed0", "mae_seed0", "r2_gain_vs_F1_seed0", "r2_gain_vs_F1_mean",
            "r2_gain_min", "r2_gain_max", "mae_gain_vs_F1_mean"]
    for (split, target, tr, ev), g in out.groupby(["held_out", "target", "trained_on", "evaluated_on"], sort=False):
        print(f"\n--- held out: {split} | {target} after listening | trained on {tr} -> scored on {ev} "
              f"(n={g.n_records.iloc[0]}) | carry-forward R2 = {g.r2_carry_forward.iloc[0]:.3f} ---")
        print(g[show].to_string(index=False))
    print(f"\nRidge alpha={ALPHA}; {FOLDS}-fold GroupKFold; seed0 = first shuffle (matches the audit file); mean/min/max are over {SEEDS} shuffles "
          "and show sensitivity to fold assignment, not independent uncertainty. MAE gain > 0 means a smaller error than F1.")


if __name__ == "__main__":
    main()
