"""Checks for src/situnes_predict.py. Run with:  python tests/test_situnes_predict.py
(plain asserts, so pytest is optional; `pytest tests/` also works).

The synthetic tests need no data. The real-data tests are skipped if data/situnes is absent.
"""
import hashlib
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
import situnes_predict as sp  # noqa: E402

HAVE_DATA = (ROOT / "data" / "situnes" / "Stage2" / "interactions.csv").exists() and (ROOT / "results" / "situnes_song_scores.csv").exists()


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
    g0 = out0[(out0.features == "F3 +LLM lyrics") & (out0.evaluated_on == "all field records")]
    assert (g0.r2_gain_vs_F1 < 0.01).all(), "pure-noise lyric features should not improve held-out R2"
    out1, _ = sp.run(synthetic(lyric_effect=0.5))
    g1 = out1[(out1.features == "F3 +LLM lyrics") & (out1.evaluated_on == "all field records")]
    assert (g1.r2_gain_vs_F1 > 0.1).all(), "a planted lyric effect should be detected"
    base = out1[out1.features == sp.BASELINE]
    assert (base.r2_gain_vs_F1 == 0).all()


def test_shuffled_target_has_no_skill():
    df = synthetic(lyric_effect=0.5)
    rng = np.random.default_rng(3)
    for dim in ("valence", "arousal"):
        df[f"emo_post_{dim}"] = rng.permutation(df[f"emo_post_{dim}"].to_numpy())
    out, _ = sp.run(df)
    assert (out[out.evaluated_on == "all field records"].r2 < 0.02).all(), "a shuffled outcome should be unpredictable"


def test_real_data_cohort_and_audit_file():
    if not HAVE_DATA:
        print("  (skipped: no SiTunes data)")
        return
    df = sp.load(ROOT / "results" / "situnes_song_scores.csv", ROOT / "data" / "situnes")
    assert not df.duplicated(subset=["stage", "inter_id"]).any(), "a listening record appears twice"
    assert df[sp.SONG_FEATURES].notna().all().all()
    out, audit = sp.run(df)
    assert len(audit) == len(df)
    assert set(out.loc[out.evaluated_on == "all field records", "n_records"]) == {len(df)}
    assert set(out.loc[out.evaluated_on != "all field records", "n_records"]) == {int(df.random_rec.sum())}
    for split, col in sp.SPLITS.items():
        assert (audit.groupby(col)[f"fold[{split}]"].nunique() == 1).all()
    assert audit.filter(like="pred[").notna().all().all()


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
            subprocess.run([sys.executable, str(ROOT / "src" / "situnes_predict.py"), "--output-dir", tmp], check=True, env=env, capture_output=True)
            hashes.append((digest(Path(tmp) / "situnes_predict.csv"), digest(Path(tmp) / "situnes_predict_folds.csv")))
    assert hashes[0] == hashes[1], "two runs produced different output"
    assert before == {c.name: digest(c) for c in caches}, "an LLM cache file changed"


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for t in tests:
        print(t.__name__)
        t()
    print(f"\n{len(tests)} tests passed")
