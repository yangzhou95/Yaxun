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
Outputs (in --output-dir):
  situnes_predict.csv        one row per split x target x feature set x evaluation subset
  situnes_predict_folds.csv  fold membership and out-of-fold predictions for the first shuffle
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


def load(song_scores, data_dir):
    """Field listening records joined to song features. One cohort for every model: complete on
    outcomes, mood before, ids and all song features."""
    songs = pd.read_csv(song_scores)
    songs = songs[songs["english"].astype(bool)]
    if songs["item_id"].duplicated().any():
        raise ValueError("song score file has duplicate item_id rows")
    field = pd.concat([pd.read_csv(Path(data_dir) / f"Stage{i}" / "interactions.csv").assign(stage=i) for i in (2, 3)], ignore_index=True)
    field["random_rec"] = field["rec_type"].isin(RANDOM_REC)
    df = field.merge(songs[["item_id"] + SONG_FEATURES], on="item_id", how="inner", validate="many_to_one")
    need = [c for pair in TARGETS.values() for c in pair] + ["user_id", "item_id"] + SONG_FEATURES
    return df.dropna(subset=need).reset_index(drop=True)


def make_model():
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), Ridge(alpha=ALPHA))


def fold_ids(groups, seed):
    """Fold number for every record; all records of a group share one fold."""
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


def run(df):
    rows, audit = [], df[["inter_id", "stage", "user_id", "item_id", "random_rec"]].copy()
    subsets = {"all field records": np.ones(len(df), bool), "random recommendations only": df["random_rec"].to_numpy()}
    for split, group_col in SPLITS.items():
        folds = [fold_ids(df[group_col].to_numpy(), s) for s in range(SEEDS)]
        for f in folds:
            check_no_leak(f, df[group_col])
        audit[f"fold[{split}]"] = folds[0]
        for target, (post, pre) in TARGETS.items():
            y = df[post].to_numpy(float)
            sets = feature_sets(pre)
            preds = {name: [oof_predict(df[cols].to_numpy(float), y, f) for f in folds] for name, cols in sets.items()}
            for name in sets:
                audit[f"pred[{split}|{target}|{name}]"] = preds[name][0]
            for sub_name, mask in subsets.items():
                r2 = {n: np.array([r2_score(y[mask], p[mask]) for p in ps]) for n, ps in preds.items()}
                for name, ps in preds.items():
                    per_fold = [r2_score(y[mask & (folds[0] == k)], ps[0][mask & (folds[0] == k)]) for k in range(FOLDS)]
                    gain = r2[name] - r2[BASELINE]
                    rows.append({
                        "held_out": split, "target": target, "evaluated_on": sub_name, "features": name, "n_features": len(sets[name]),
                        "n_records": int(mask.sum()), "n_listeners": int(df.loc[mask, "user_id"].nunique()), "n_songs": int(df.loc[mask, "item_id"].nunique()),
                        "r2": r2[name].mean(), "r2_min": r2[name].min(), "r2_max": r2[name].max(),
                        "r2_fold_sd_first_shuffle": float(np.std(per_fold, ddof=1)),
                        "mae": float(np.mean([mean_absolute_error(y[mask], p[mask]) for p in ps])),
                        "r2_gain_vs_F1": gain.mean(), "gain_min": gain.min(), "gain_max": gain.max(), "share_shuffles_gain_positive": float((gain > 0).mean()),
                        "r2_carry_forward": r2_score(y[mask], df.loc[mask, pre]),  # predicting "mood after = mood before"
                    })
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

    for (split, target, sub), g in out.groupby(["held_out", "target", "evaluated_on"], sort=False):
        print(f"\n--- held out: {split} | {target} after listening | {sub} (n={g.n_records.iloc[0]}) | carry-forward R2 = {g.r2_carry_forward.iloc[0]:.3f} ---")
        print(g[["features", "r2", "r2_fold_sd_first_shuffle", "mae", "r2_gain_vs_F1", "gain_min", "gain_max", "share_shuffles_gain_positive"]].to_string(index=False))
    print(f"\nRidge alpha={ALPHA}; out-of-fold R2 averaged over {SEEDS} shuffles of {FOLDS}-fold GroupKFold. "
          "'Random recommendations only' scores the same predictions on that subset (models are trained on all records).")


if __name__ == "__main__":
    main()
