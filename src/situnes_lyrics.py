"""Fetch lyrics for the SiTunes songs that participants actually listened to.

SiTunes ships titles and artists but no lyrics. This looks each played song up on
LRCLIB (https://lrclib.net, a free public lyrics database, no key needed) and keeps a
match only if title and artist both agree closely.

Usage:  python src/situnes_lyrics.py [--all]     # --all also fetches songs nobody played
Output: data/situnes/lyrics/<item_id>.txt and data/situnes/lyrics_index.csv
Re-running skips songs already looked up. Lyrics are copyrighted: keep them out of git.
"""
import argparse
import json
import re
import time
import unicodedata
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from difflib import SequenceMatcher
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
BASE = ROOT / "data" / "situnes"
API = "https://lrclib.net/api/search?"
UA = {"User-Agent": "lyrics-research-script/0.1"}
MIN_TITLE, MIN_ARTIST = 0.85, 0.7
VERSION_SUFFIX = re.compile(
    r"\s+-\s+(?:\d{4}\s+)?(?:remaster(?:ed)?|live|radio edit|album version|"
    r"single version|mono|stereo|bonus track)\b.*$", re.IGNORECASE
)


def clean_title(s):
    """Remove version annotations, preserving meaningful text after a dash."""
    return VERSION_SUFFIX.sub("", re.sub(r"\(.*?\)|\[.*?\]", " ", str(s))).strip()


def norm(s):
    if pd.isna(s):
        return ""
    s = unicodedata.normalize("NFKD", str(s)).encode("ascii", "ignore").decode().lower()
    s = re.sub(r"\bfeat\..*$", " ", clean_title(s))
    return re.sub(r"[^a-z0-9]+", " ", s).strip()


def sim(a, b):
    return SequenceMatcher(None, a, b).ratio() if a and b else 0.0


def artist_similarity(artist, matched):
    if pd.isna(artist) or pd.isna(matched):
        return 0.0
    # Keep the full name too: '&' can be part of a band name, e.g. Brooks & Dunn.
    artists = [artist] + [a.strip() for a in re.split(r"[、,;&]", str(artist)) if a.strip()]
    return max(sim(norm(a), norm(matched)) for a in artists)


def audit_matches(index, metadata):
    """Recheck cached matches against authoritative titles, without refetching lyrics."""
    cols = ["item_id", "music", "singer"]
    pairs = index.drop(columns=["music", "singer"], errors="ignore").merge(
        metadata[cols], on="item_id", how="left", validate="one_to_one"
    )
    rows = []
    for r in pairs.itertuples():
        title_score = sim(norm(r.music), norm(r.matched_title))
        artist_score = artist_similarity(r.singer, r.matched_artist)
        valid = r.status == "ok" and title_score >= MIN_TITLE and artist_score >= MIN_ARTIST
        rows.append({"item_id": r.item_id, "music": r.music, "singer": r.singer,
                     "matched_title": r.matched_title, "matched_artist": r.matched_artist,
                     "lyric_match_valid": valid, "title_similarity_checked": title_score,
                     "artist_similarity_checked": artist_score})
    return pd.DataFrame(rows)


def search(title, artist):
    url = API + urllib.parse.urlencode({"track_name": title, "artist_name": artist})
    for attempt in range(4):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=30) as r:
                return json.load(r)
        except Exception:
            time.sleep(2 * (attempt + 1))
    return None


def lookup(row):
    artists = [a.strip() for a in re.split(r"[、,;&]", str(row.singer)) if a.strip()]
    title = clean_title(row.music) or str(row.music)
    hits = search(title, artists[0])
    if hits is None:
        return {"item_id": row.item_id, "status": "request_failed"}
    best = None
    for h in hits:
        ts = sim(norm(row.music), norm(h.get("trackName")))
        as_ = artist_similarity(row.singer, h.get("artistName"))
        if ts < MIN_TITLE or as_ < MIN_ARTIST:
            continue
        gap = abs((h.get("duration") or 0) - row.duration / 1000)
        has_text = bool(h.get("plainLyrics"))
        key = (has_text, -gap)  # prefer a version that has lyrics, then the closest running time
        if best is None or key > best[0]:
            best = (key, h, ts, as_, gap)
    if best is None:
        return {"item_id": row.item_id, "status": "not_found"}
    _, h, ts, as_, gap = best
    text = (h.get("plainLyrics") or "").strip()
    status = "ok" if text else ("instrumental" if h.get("instrumental") else "no_text")
    if text:
        (BASE / "lyrics" / f"{row.item_id}.txt").write_text(text + "\n", encoding="utf8")
    return {"item_id": row.item_id, "status": status, "matched_title": h.get("trackName"), "matched_artist": h.get("artistName"),
            "title_similarity": round(ts, 2), "artist_similarity": round(as_, 2), "duration_gap_s": round(gap, 1),
            "n_words": len(text.split())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--all", action="store_true", help="look up all 936 songs, not only the played ones")
    args = ap.parse_args()

    meta = pd.read_csv(BASE / "music_metadata" / "music_info_withname.csv").dropna(subset=["i_id_c"])
    meta["item_id"] = meta["i_id_c"].astype(int)
    played = set().union(*(set(pd.read_csv(BASE / f"Stage{i}" / "interactions.csv")["item_id"]) for i in (1, 2, 3)))
    todo = meta if args.all else meta[meta["item_id"].isin(played)]
    print(f"{len(played)} songs were played; {len(todo)} of the selected songs have metadata")

    (BASE / "lyrics").mkdir(exist_ok=True)
    index = BASE / "lyrics_index.csv"
    done = pd.read_csv(index) if index.exists() else pd.DataFrame(columns=["item_id", "status"])
    done = done[done["status"] != "request_failed"]
    todo = todo[~todo["item_id"].isin(done["item_id"])]
    print(f"{len(done)} already looked up, {len(todo)} to do")

    with ThreadPoolExecutor(4) as pool:
        new = list(pool.map(lookup, todo[["item_id", "music", "singer", "duration"]].itertuples(index=False)))
    metadata_cols = ["music", "singer", "general_genre", "instrumentalness"]
    out = pd.concat([done, pd.DataFrame(new)], ignore_index=True).drop(columns=metadata_cols, errors="ignore").merge(
        meta[["item_id"] + metadata_cols], on="item_id", how="left", validate="one_to_one").sort_values("item_id")
    out.to_csv(index, index=False)
    print(out["status"].value_counts().to_string())


if __name__ == "__main__":
    main()
