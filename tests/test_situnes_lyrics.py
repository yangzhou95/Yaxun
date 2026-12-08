"""Guard against collisions between dash-separated song titles."""
from pathlib import Path
import sys
import unittest

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from situnes_lyrics import MIN_TITLE, artist_similarity, audit_matches, norm, sim


class MatchTests(unittest.TestCase):
    def test_different_tracks_after_dash_do_not_match(self):
        for source, wrong in [("N-pepa - Push It", "N-Pepa - Shoop"),
                              ("American Rejects - The Last Song", "American Rejects - It Ends Ton")]:
            self.assertLess(sim(norm(source), norm(wrong)), MIN_TITLE)

    def test_known_version_suffixes_still_match(self):
        for title in ["Song - Live", "Song - 2015 Remastered", "Song (Remastered)"]:
            self.assertEqual(norm(title), "song")

    def test_band_name_with_ampersand_is_not_only_treated_as_collaboration(self):
        self.assertEqual(artist_similarity("Brooks & Dunn", "Brooks & Dunn"), 1.)
        self.assertEqual(artist_similarity(None, "None"), 0.)

    def test_audit_uses_source_metadata_instead_of_stale_index_metadata(self):
        index = pd.DataFrame({"item_id": [19, 175], "status": ["ok", "ok"],
                              "music": [None, "N-pepa - Push It"], "singer": [None, "Salt"],
                              "matched_title": ["Make Your Own Kind Of Music", "N-Pepa - Shoop"],
                              "matched_artist": ["Mama Cass Elliot", "Salt"]})
        metadata = pd.DataFrame({"item_id": [19, 175],
                                 "music": ["Make Your Own Kind Of Music", "N-pepa - Push It"],
                                 "singer": ["Mama Cass Elliot", "Salt"]})
        audit = audit_matches(index, metadata).set_index("item_id")
        self.assertTrue(audit.loc[19, "lyric_match_valid"])
        self.assertFalse(audit.loc[175, "lyric_match_valid"])


if __name__ == "__main__":
    unittest.main()
