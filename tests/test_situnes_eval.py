"""Offline regression checks for SiTunes covariance structure and rating caches."""
import json
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import situnes_eval as analysis


class CacheTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.patch = patch.object(analysis, "ROOT", self.root)
        self.patch.start()
        self.addCleanup(self.patch.stop)
        self.songs = pd.DataFrame({"item_id": [7], "lyrics": ["test text"]})

    def write_cache(self, rows):
        path = self.root / "results/llm/situnes_test.jsonl"
        path.parent.mkdir(parents=True)
        path.write_text("".join(json.dumps(r) + "\n" for r in rows))
        return path

    def test_complete_cache_needs_no_client_or_credentials_and_is_unchanged(self):
        path = self.write_cache([{"item_id": 7, "valence": 3, "arousal": 4, "dominance": 5}])
        before = path.read_bytes()
        with patch.dict(os.environ, {}, clear=True), patch("openai.OpenAI", side_effect=AssertionError("client initialized")):
            for cache_only in (False, True):
                scores = analysis.run_llm(self.songs, "test", cache_only=cache_only)
                self.assertEqual(scores.iloc[0].llm_valence, 3)
        self.assertEqual(path.read_bytes(), before)

    def test_cache_only_missing_file_never_creates_cache_or_client(self):
        with patch("openai.OpenAI", side_effect=AssertionError("client initialized")):
            with self.assertRaisesRegex(ValueError, "1 songs lack successful ratings"):
                analysis.run_llm(self.songs, "test", cache_only=True)
        self.assertFalse((self.root / "results").exists())

    def test_failed_cache_is_rejected_without_mutation(self):
        path = self.write_cache([{"item_id": 7, "error": "previous failure"}])
        before = path.read_bytes()
        with patch("openai.OpenAI", side_effect=AssertionError("client initialized")):
            with self.assertRaises(ValueError):
                analysis.run_llm(self.songs, "test", cache_only=True)
        self.assertEqual(path.read_bytes(), before)


class MixedModelTests(unittest.TestCase):
    def test_shared_song_implies_covariance_across_different_listeners(self):
        data = pd.DataFrame({"user_id": [1, 1, 2, 2], "item_id": [10, 11, 10, 11],
                             "outcome": [.1, .8, .2, .9], "before": [.2, .4, .3, .5],
                             "lyric": [1., 2., 1., 2.]})
        def capture(model, **kwargs):
            return SimpleNamespace(model=model)
        with patch("statsmodels.regression.mixed_linear_model.MixedLM.fit", autospec=True, side_effect=capture):
            fitted, n = analysis.mixed(data, "outcome", "before", ["lyric"])
        self.assertEqual(n, 4)
        designs = {}
        for name, matrices in zip(fitted.model.exog_vc.names, fitted.model.exog_vc.mats):
            self.assertEqual(len(matrices), 1, "random effects must be shared across all records")
            z = matrices[0].toarray()
            designs[name] = z @ z.T
        # Rows 0 and 2 share a song across listeners; rows 0 and 1 share a listener.
        self.assertEqual(designs["song"][0, 2], 1)
        self.assertEqual(designs["listener"][0, 2], 0)
        self.assertEqual(designs["listener"][0, 1], 1)
        self.assertEqual(designs["song"][0, 1], 0)
        self.assertEqual(designs["song"][0, 3] + designs["listener"][0, 3], 0)

    def test_real_crossed_fit_recovers_simulated_record_level_effect(self):
        rng = np.random.default_rng(37)
        user = np.repeat(np.arange(12), 40)
        song = np.tile(np.repeat(np.arange(20), 2), 12)
        before = rng.normal(size=len(user))
        lyric = rng.normal(size=len(user))
        outcome = .7 * before + .4 * lyric + rng.normal(0, .4, 12)[user] + rng.normal(0, .3, 20)[song] + rng.normal(0, .2, len(user))
        data = pd.DataFrame(dict(user_id=user, item_id=song, before=before, lyric=lyric, outcome=outcome))
        fitted, n = analysis.mixed(data, "outcome", "before", ["lyric"])
        self.assertTrue(fitted.converged)
        self.assertEqual(n, 480)
        expected = .4 * data.lyric.std() / data.outcome.std()
        self.assertAlmostEqual(fitted.params["lyric"], expected, delta=.06)
        self.assertEqual((fitted.n_listeners, fitted.n_songs), (12, 20))

    def test_constant_columns_fail_clearly(self):
        with self.assertRaisesRegex(ValueError, "constant or invalid"):
            analysis.z(pd.Series([1., 1., 1.], name="constant"))


if __name__ == "__main__":
    unittest.main()
