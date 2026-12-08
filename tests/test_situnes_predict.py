"""Checks for src/situnes_predict.py. Run with:  python tests/test_situnes_predict.py
(plain asserts, so pytest is optional; `pytest tests/` also works).

The synthetic tests need no data. The real-data tests are skipped if data/situnes is absent.
"""
import hashlib
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
import situnes_predict as sp  # noqa: E402

# SITUNES_SONG_SCORES lets the tests run against a song-score file from another worktree.
SCORES = Path(os.environ.get("SITUNES_SONG_SCORES", ROOT / "results" / "situnes_song_scores.csv"))
DATA = ROOT / "data" / "situnes"
HAVE_DATA = (DATA / "Stage2" / "interactions.csv").exists() and SCORES.exists()
ALL_ALL = lambda out: out[(out.trained_on == sp.ALL) & (out.evaluated_on == sp.ALL)]


def synthetic(n_users=12, n_songs=40, n=600, seed=0, lyric_effect=0.0):
    rng = np.random.default_rng(seed)
    songs = pd.DataFrame({"item_id": np.arange(n_songs), **{c: rng.normal(size=n_songs) for c in sp.SONG_FEATURES}})
    df = pd.DataFrame({"inter_id": np.arange(n), "stage": 2, "user_id": rng.integers(0, n_users, n), "item_id": rng.integers(0, n_songs, n),
                       "random_rec": rng.random(n) < 0.3}).merge(songs, on="item_id")
    for dim in ("valence", "arousal"):
        df[f"emo_pre_{dim}"] = rng.normal(size=len(df))
        df[f"emo_post_{dim}"] = 0.6 * df[f"emo_pre_{dim}"] + lyric_effect * df[f"llm_{dim}"] + rng.normal(scale=0.5, size=len(df))
    return df


def test_folds_never_split_a_group():
    df = synthetic()
    for col in ("item_id", "user_id"):
        for seed in range(5):
            fold = sp.fold_ids(df[col].to_numpy(), seed)
            assert set(np.unique(fold)) == set(range(sp.FOLDS))
            assert (pd.Series(fold).groupby(df[col].to_numpy()).nunique() == 1).all(), "a group is spread over several folds"
            sp.check_no_leak(fold, df[col])


def test_leak_check_catches_a_split_group():
    groups = np.array([1, 1, 2, 2, 3, 3])
    try:
        sp.check_no_leak(np.array([0, 1, 1, 1, 2, 2]), groups)  # group 1 is in folds 0 and 1
    except AssertionError:
        return
    raise AssertionError("check_no_leak accepted a group that appears in two folds")


def test_identity_columns_are_not_predictors():
    for _, pre in sp.TARGETS.values():
        for cols in sp.feature_sets(pre).values():
            assert not {"user_id", "item_id", "inter_id", "stage", "random_rec"} & set(cols)
            assert not any(c.startswith("emo_post") for c in cols), "an outcome is used as a predictor"
            assert [c for c in cols if c.startswith("emo_pre")] == [pre], "only same-dimension mood before is allowed"


def test_preprocessing_is_fitted_on_training_fold_only():
    # If scaling or imputation saw the test fold, an extreme test-fold value would change the fitted model.
    rng = np.random.default_rng(1)
    X, y, fold = rng.normal(size=(60, 3)), rng.normal(size=60), np.repeat(np.arange(5), 12)
    X2 = X.copy()
    X2[fold == 0, 1] += 1000.0  # extreme values in the fold that will be held out
    X3 = X.copy()
    X3[0, 2] = np.nan  # a missing value in a test record must be imputed from training data, not crash
    assert np.isfinite(sp.oof_predict(X3, y, fold)).all()
    # Direct check: the scaler inside the model for fold 0 has the mean of the training rows only.
    m = sp.make_model().fit(X2[fold != 0], y[fold != 0])
    assert np.allclose(m.named_steps["standardscaler"].mean_, X2[fold != 0].mean(0))
    assert abs(m.named_steps["standardscaler"].mean_[1]) < 5, "test-fold values leaked into the scaler"


def test_no_signal_gives_no_gain_and_real_signal_is_found():
    out0, _ = sp.run(synthetic(lyric_effect=0.0))
    g0 = ALL_ALL(out0)
    assert (g0[g0.features == "F3 +LLM lyrics"].r2_gain_vs_F1_mean < 0.01).all(), "pure-noise lyric features should not improve held-out R2"
    out1, _ = sp.run(synthetic(lyric_effect=0.5))
    g1 = ALL_ALL(out1)
    f3 = g1[g1.features == "F3 +LLM lyrics"]
    assert (f3.r2_gain_vs_F1_mean > 0.1).all() and (f3.mae_gain_vs_F1_mean > 0).all(), "a planted lyric effect should be detected"
    base = out1[out1.features == sp.BASELINE]
    assert (base.r2_gain_vs_F1_mean == 0).all() and (base.mae_gain_vs_F1_mean == 0).all()


def test_shuffled_target_has_no_skill():
    df = synthetic(lyric_effect=0.5)
    rng = np.random.default_rng(3)
    for dim in ("valence", "arousal"):
        df[f"emo_post_{dim}"] = rng.permutation(df[f"emo_post_{dim}"].to_numpy())
    out, _ = sp.run(df)
    assert (ALL_ALL(out).r2_mean_over_shuffles < 0.02).all(), "a shuffled outcome should be unpredictable"


def test_random_only_models_never_see_other_records():
    # Give the non-random records a strong lyric effect and the random ones none. A model trained on
    # random records alone must find no gain; a model trained on everything will.
    df = synthetic(n=900, lyric_effect=0.0, seed=5)
    for dim in ("valence", "arousal"):
        df.loc[~df.random_rec, f"emo_post_{dim}"] += 1.0 * df.loc[~df.random_rec, f"llm_{dim}"]
    out, audit = sp.run(df)
    f3 = out[out.features == "F3 +LLM lyrics"]
    own = f3[(f3.trained_on == sp.RANDOM) & (f3.evaluated_on == sp.RANDOM)]
    assert (own.r2_gain_vs_F1_mean < 0.01).all(), "random-only training was influenced by non-random records"
    assert (own.n_records == int(df.random_rec.sum())).all()
    assert (ALL_ALL(f3).r2_gain_vs_F1_mean > 0.05).all()
    assert set(out.trained_on + " -> " + out.evaluated_on) == {f"{sp.ALL} -> {sp.ALL}", f"{sp.ALL} -> {sp.RANDOM}", f"{sp.RANDOM} -> {sp.RANDOM}"}
    rand_cols = [c for c in audit.columns if "trained on random" in c]
    assert audit.loc[~df.random_rec.to_numpy(), rand_cols].isna().all().all(), "non-random records got a random-only fold or prediction"
    assert audit.loc[df.random_rec.to_numpy(), rand_cols].notna().all().all()


def test_seed0_metrics_can_be_recomputed_from_the_audit_file():
    from sklearn.metrics import mean_absolute_error, r2_score

    df = synthetic(lyric_effect=0.3, seed=7)
    out, audit = sp.run(df)
    for r in out.itertuples():
        tag = "trained on all" if r.trained_on == sp.ALL else "trained on random"
        pred = audit[f"pred[{r.held_out}|{r.target}|{tag}|{r.features}]"]
        mask = audit.random_rec if r.evaluated_on == sp.RANDOM else pd.Series(True, index=audit.index)
        y = audit[f"y[{r.target}]"]
        assert np.isclose(r.r2_seed0, r2_score(y[mask], pred[mask])), "r2_seed0 does not match the audit predictions"
        assert np.isclose(r.mae_seed0, mean_absolute_error(y[mask], pred[mask]))
    assert set(out.folds) == {sp.FOLDS} and set(out.shuffles) == {sp.SEEDS} and set(out.model) == {f"ridge(alpha={sp.ALPHA})"}


def test_too_few_groups_is_a_clear_error_and_tiny_subsets_give_nan():
    try:
        sp.fold_ids(np.array([1, 1, 2, 2, 3]), 0)
    except ValueError as e:
        assert "at least" in str(e)
    else:
        raise AssertionError("fewer groups than folds was accepted")
    y = np.arange(20.0)
    assert np.isnan(sp.safe(lambda a, b: 1.0, y, y, np.arange(20) < sp.MIN_EVAL - 1))
    assert np.isnan(sp.safe(lambda a, b: 1.0, np.ones(20), y, np.ones(20, bool))), "a constant outcome has no R2"
    assert sp.safe(lambda a, b: 1.0, y, y, np.ones(20, bool)) == 1.0


def _write_scores(tmp, **overrides):
    songs = pd.DataFrame({"item_id": [1, 2, 3], "english": [True, True, True], "lyric_match_valid": [True, True, False],
                          **{c: [0.1, 0.2, 0.3] for c in sp.SONG_FEATURES}})
    for k, v in overrides.items():
        songs[k] = v
    data = Path(tmp) / "data"
    for stage in (2, 3):
        (data / f"Stage{stage}").mkdir(parents=True, exist_ok=True)
        pd.DataFrame({"inter_id": [1, 2, 3], "user_id": [1, 2, 3], "item_id": [1, 2, 3], "rec_type": ["Rand", "GCN", "Random"],
                      "emo_pre_valence": 0.1, "emo_pre_arousal": 0.1, "emo_post_valence": 0.2, "emo_post_arousal": 0.2}
                     ).to_csv(data / f"Stage{stage}" / "interactions.csv", index=False)
    path = Path(tmp) / "scores.csv"
    songs.to_csv(path, index=False)
    return path, data


def test_load_honours_flags_and_rejects_non_boolean_values():
    with tempfile.TemporaryDirectory() as tmp:
        path, data = _write_scores(tmp)
        df = sp.load(path, data)
        assert set(df.item_id) == {1, 2}, "a song with an invalid lyric match was kept"
        assert df.random_rec.tolist() == [True, False, True, False]
        path, data = _write_scores(tmp, english=[True, False, True])
        assert set(sp.load(path, data).item_id) == {1}
        for column, bad in [("english", [True, None, True]), ("lyric_match_valid", [True, "yes", False]), ("english", [1, 2, 0])]:
            path, data = _write_scores(tmp, **{column: bad})
            try:
                sp.load(path, data)
            except ValueError as e:
                assert column in str(e)
            else:
                raise AssertionError(f"non-boolean {column} values {bad} were accepted")
        path, data = _write_scores(tmp, item_id=[1, 1, 3])
        try:
            sp.load(path, data)
        except ValueError:
            pass
        else:
            raise AssertionError("duplicate item_id rows were accepted")


def test_real_data_cohort_and_audit_file():
    if not HAVE_DATA:
        print("  (skipped: no SiTunes data)")
        return
    scores = pd.read_csv(SCORES)
    df = sp.load(SCORES, DATA)
    assert not df.duplicated(subset=["stage", "inter_id"]).any(), "a listening record appears twice"
    assert df[sp.SONG_FEATURES].notna().all().all()
    assert scores.set_index("item_id").loc[df.item_id.unique(), "english"].all()
    if "lyric_match_valid" in scores:
        assert scores.set_index("item_id").loc[df.item_id.unique(), "lyric_match_valid"].all(), "an invalid lyric match is in the cohort"
    out, audit = sp.run(df)
    assert len(audit) == len(df)
    assert set(ALL_ALL(out).n_records) == {len(df)}
    assert set(out.loc[out.evaluated_on == sp.RANDOM, "n_records"]) == {int(df.random_rec.sum())}
    for split, col in sp.SPLITS.items():
        assert (audit.groupby(col)[f"fold[{split}|trained on all]"].nunique() == 1).all()
        assert (audit[audit.random_rec].groupby(col)[f"fold[{split}|trained on random]"].nunique() == 1).all()
    assert audit.filter(like="trained on all").notna().all().all()
    assert out.filter(like="r2").notna().all().all() and out.filter(like="mae").notna().all().all()


def test_real_run_is_deterministic_offline_and_leaves_caches_alone():
    if not HAVE_DATA:
        print("  (skipped: no SiTunes data)")
        return
    digest = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
    caches = sorted((ROOT / "results" / "llm").glob("*.jsonl"))
    before = {c.name: digest(c) for c in caches}
    env = {"PATH": "/usr/bin:/bin", "OPENAI_API_KEY": "", "http_proxy": "http://127.0.0.1:9", "https_proxy": "http://127.0.0.1:9"}
    hashes = []
    for _ in range(2):
        with tempfile.TemporaryDirectory() as tmp:
            subprocess.run([sys.executable, str(ROOT / "src" / "situnes_predict.py"), "--song-scores", str(SCORES), "--output-dir", tmp],
                           check=True, env=env, capture_output=True)
            hashes.append((digest(Path(tmp) / "situnes_predict.csv"), digest(Path(tmp) / "situnes_predict_folds.csv")))
    assert hashes[0] == hashes[1], "two runs produced different output"
    assert before == {c.name: digest(c) for c in caches}, "an LLM cache file changed"


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for t in tests:
        print(t.__name__)
        t()
    print(f"\n{len(tests)} tests passed")
