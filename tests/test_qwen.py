"""Checks for the Qwen analysis code that need no model, GPU or dataset.

Run:  python tests/test_qwen.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
import qwen_common as qc
import situnes_predict as sp
import situnes_qwen_predict as tq
from qwen_probe import oof_nested, outer_folds


def toy(n=240, layers=3, d=12, seed=0):
    """Embeddings where only layer 1 carries the label."""
    rng = np.random.default_rng(seed)
    y = rng.normal(size=n)
    E = rng.normal(size=(n, layers, d)).astype(np.float32)
    E[:, 1, 0] += 3 * y
    return E, y


def test_clean_lines_and_groups():
    assert qc.clean_lines("[Chorus]\nla la\n\n  [x] hey  \n") == ["la la", "hey"]
    df = pd.DataFrame({"Artist": ["A", "A", "B", "C"], "lines": [["one"], ["two"], ["One!"], ["three"]]})
    g = qc.merge_groups(df)
    assert g[0] == g[1], "same artist, same group"
    assert g[0] == g[2], "identical lyrics pull two artists into one group"
    assert g[3] != g[0]


def test_best_layer_is_found_and_direction_matches_probe():
    E, y = toy()
    layer, probe = qc.fit_best_layer(E, y)
    assert layer == 1
    w, b = qc.probe_direction(probe)
    assert np.allclose(E[:, 1] @ w + b, probe.predict(E[:, 1]), atol=1e-5), "y = bias + w.x must equal the pipeline"


def test_mean_pooled_probe_decomposes_exactly_over_tokens():
    """prediction on the pooled vector == mean of per-token scores (the identity the attribution relies on)."""
    E, y = toy()
    _, probe = qc.fit_best_layer(E, y)
    w, b = qc.probe_direction(probe)
    tokens = np.random.default_rng(1).normal(size=(17, E.shape[2]))
    assert np.isclose(tokens.mean(0) @ w + b, (tokens @ w + b).mean())


def test_nested_cv_keeps_groups_apart_and_predicts():
    E, y = toy()
    groups = np.repeat(np.arange(60), 4)
    folds = outer_folds(groups)
    for tr, te in folds:
        assert not set(groups[tr]) & set(groups[te])
    pred, chosen = oof_nested(E, y, folds)
    assert set(chosen) == {1} and np.corrcoef(pred, y)[0, 1] > 0.8


def records(n_users=12, n_songs=40, n=400, seed=0):
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({"user_id": rng.integers(0, n_users, n), "item_id": rng.integers(0, n_songs, n)})
    df["emo_pre_valence"] = rng.normal(size=n)
    song = rng.normal(size=n_songs)
    df["audio_valence"], df["audio_energy"] = rng.normal(size=n_songs)[df.item_id], rng.normal(size=n_songs)[df.item_id]
    y = 0.6 * df.emo_pre_valence + 0.8 * song[df.item_id] + rng.normal(scale=0.3, size=n)
    return df, y.to_numpy(), song


def test_oof_uses_song_features_and_in_fold_pca():
    df, y, song = records()
    fold = sp.fold_ids(df.item_id.to_numpy(), 0)
    base = ["emo_pre_valence"] + sp.AUDIO
    r2_base = sp.r2_score(y, tq.oof(df, y, fold, base))
    r2_feat = sp.r2_score(y, tq.oof(df, y, fold, base, song_feats=song[df.item_id][:, None]))
    assert r2_feat > r2_base + 0.2, "an informative song feature must help"
    rng = np.random.default_rng(1)
    emb_song = np.outer(song, rng.normal(size=30)) + rng.normal(scale=0.1, size=(len(song), 30))
    r2_pca = sp.r2_score(y, tq.oof(df, y, fold, base, emb=emb_song[df.item_id.to_numpy()]))
    assert r2_pca > r2_base + 0.2, "in-fold principal components of an informative embedding must help"


def test_bootstrap_interval_brackets_a_real_gain_and_zero_for_no_gain():
    df, y, song = records()
    fold = sp.fold_ids(df.item_id.to_numpy(), 0)
    base = ["emo_pre_valence"] + sp.AUDIO
    p0 = tq.oof(df, y, fold, base)
    p1 = tq.oof(df, y, fold, base, song_feats=song[df.item_id][:, None])
    old, tq.BOOT = tq.BOOT, 300
    try:
        lo, hi, _, _ = tq.bootstrap_gain(df, y, p1, p0, np.random.default_rng(0))
        assert lo > 0, "a large real gain should exclude zero"
        lo, hi, _, _ = tq.bootstrap_gain(df, y, p0, p0, np.random.default_rng(0))
        assert lo == 0 == hi, "identical predictions give exactly zero gain"
    finally:
        tq.BOOT = old
    w = np.ones(len(y))
    assert np.isclose(tq.r2w(y, p0, w), sp.r2_score(y, p0)), "weighted R2 with unit weights equals R2"


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for t in tests:
        t()
        print("ok  ", t.__name__)
    print(f"\n{len(tests)} tests passed")
