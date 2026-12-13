"""Download and verify every dataset and lexicon this project uses.

Usage:
    python src/download_data.py                      # everything, into ./data
    python src/download_data.py --data-dir /path     # somewhere else
    python src/download_data.py --only merge nrc_vad # a subset
    python src/download_data.py --no-audio           # skip the Emotify audio clips (363 MB)
    python src/download_data.py --verify-only        # check what is already on disk

Needs `gdown` (in requirements.txt) for PMEmo, which is hosted on Google Drive.
Re-running is safe: files already present with the right checksum are not downloaded again.
Downloads must match the pinned checksum before they replace a local file or are extracted.
--verify-only checks the pinned source files (including archives), compares extracted files byte
for byte with their archive members, then checks the dataset layout and table shapes.

Resulting layout (about 2.6 GB with everything):
    data/emobank/emobank.csv
    data/emotify/data.csv, data/emotify/{classical,electronic,pop,rock}/*.mp3
    data/merge/MERGE_Lyrics_{Complete,Balanced}/
    data/pmemo/PMEmo2019/
    data/lexicons/nrc_vad/NRC-VAD-Lexicon-v2.1/
    data/situnes/{Stage1,Stage2,Stage3,music_metadata}/   (lyrics are fetched separately by situnes_lyrics.py)
"""
import argparse
import csv
import hashlib
import shutil
import sys
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
UA = {"User-Agent": "Mozilla/5.0 (research data download script)"}

ZENODO = "https://zenodo.org/api/records/13939205/files/{}/content"
EMOTIFY = "http://www2.projects.science.uu.nl/memotion/emotifydata/{}"
# SiTunes is pinned to one commit of its GitHub repository so the files cannot change underneath us.
SITUNES = "https://raw.githubusercontent.com/JiayuLi-997/SiTunes_dataset/aea53feca9ba092406b5b95a3976dba0b44c568f/SiTunes/{}"
SITUNES_FILES = [
    ("Stage1/interactions.csv", "032453ab294a4e1b20f32ad652a55b256dc5ac527e3dd5eeb761c4579ee75f74"),
    ("Stage2/interactions.csv", "cc58be9e8ecec613f01e22e9d1ad4f76cac6d152f2b0c4dafb69b306f0b12f87"),
    ("Stage2/env.json", "236611f069f57b62c79e27588a6adb1c05c7400dc4704c3310e0b46d54dcaaa8"),
    ("Stage2/wrist.npy", "2777fb8894d5afe8f7d7087ccf0979c09267c9801792eda02c72ccb6b1429935"),
    ("Stage3/interactions.csv", "074c335396510c563d24c22942d0e042534d1d6ad5ce2b352a4b6a22298adfd3"),
    ("Stage3/env.json", "9a5e7a067014554ee3cea41a1294b0ba099ebbc0a169fea04a051d8b114fa0b2"),
    ("Stage3/wrist.npy", "62bc991752e695b01a89bb2384634311d6bbb583cf6367ce56a5d032a0324f2a"),
    ("music_metadata/music_info_withname.csv", "88f9d88a2a57777243ecd7f90dfc73bfb22205f3ded206ca9e76693d730470e8"),
]

# name -> list of (relative path, url or gdrive:<id>, sha256, unzip?)
FILES = {
    "emobank": [
        ("emobank/emobank.csv",
         "https://raw.githubusercontent.com/JULIELab/EmoBank/master/corpus/emobank.csv",
         "1ade4a4a453e880c0f39d0536d2b355e8a716e0cf88236c64cdb4d438cf9605b", False),
    ],
    "emotify": [
        ("emotify/data.csv", EMOTIFY.format("data.csv"),
         "32229d7329e1245af3f9bd2e7005f51e1c8582ae1e48b9afa5cacb8cdcb65d71", False),
        ("emotify/emotifymusic.zip", EMOTIFY.format("emotifymusic.zip"),
         "da321e98f773b810b7c8778a05435128d694acb8e9da04fcc87e6c24076158c5", True),
    ],
    "merge": [
        ("merge/MERGE_Lyrics_Complete.zip", ZENODO.format("MERGE_Lyrics_Complete.zip"),
         "39d389fad386396f45c685435088f30c51904302c7ad01f797416782da1e667c", True),
        ("merge/MERGE_Lyrics_Balanced.zip", ZENODO.format("MERGE_Lyrics_Balanced.zip"),
         "2f48de79d36dd8be5a80d5df79d950e2d24dddba0a94501c89c9e6535132b105", True),
    ],
    "pmemo": [
        ("pmemo/README.txt", "gdrive:1KQ0zjRiBQynnHyVPU7DGpUWvtPmCBOcq",
         "76c5581a044fce7364f889fa63c910cc41484a2333afb2faf163b3ceaeef1a94", False),
        ("pmemo/PMEmo2019.zip", "gdrive:1UzC3NCDj30j9Ba7i5lkMzWO5gFqSr0OJ",
         "acfcd0e5aefd3905458e73a583aa17e667fe96f58defe1908196b11b1034b198", True),
    ],
    "nrc_vad": [
        ("lexicons/nrc_vad/NRC-VAD-Lexicon-v2.1.zip",
         "https://saifmohammad.com/WebDocs/Lexicons/NRC-VAD-Lexicon-v2.1.zip",
         "8bcd04831ffda149f683f8d3091c76a3aee138ee3aa1924b67b50b9416d37df0", True),
    ],
    "situnes": [(f"situnes/{rel}", SITUNES.format(rel), digest, False) for rel, digest in SITUNES_FILES],
}
EMOTIFY_AUDIO = "emotify/emotifymusic.zip"


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch(url, dest, digest):
    tmp = dest.with_name(dest.name + ".part")
    try:
        if url.startswith("gdrive:"):
            try:
                import gdown
            except ImportError:
                sys.exit("PMEmo is on Google Drive and needs gdown:  pip install gdown")
            if gdown.download(id=url.split(":", 1)[1], output=str(tmp), quiet=True) is None:
                raise RuntimeError("Google Drive download failed (quota or permissions)")
        else:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=120) as r, open(tmp, "wb") as f:
                shutil.copyfileobj(r, f, 1 << 20)
        got = sha256(tmp)
        if got != digest:
            raise RuntimeError(f"checksum mismatch for {dest.name}: expected {digest}, got {got}; local file preserved. "
                               "This study requires the pinned version; review any upstream update before changing the pin.")
        tmp.replace(dest)
    finally:
        tmp.unlink(missing_ok=True)


def unzip(path):
    """Extract next to the archive, refusing entries that would land outside it."""
    dest = path.parent.resolve()
    with zipfile.ZipFile(path) as z:
        for name in z.namelist():
            if not (dest / name).resolve().is_relative_to(dest):
                raise RuntimeError(f"unsafe path in {path.name}: {name}")
        z.extractall(dest, [n for n in z.namelist() if not n.startswith("__MACOSX/")])


def download(name, data, skip):
    for rel, url, digest, is_zip in FILES[name]:
        if rel in skip:
            print(f"  skip   {rel}")
            continue
        path = data / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.exists() and sha256(path) == digest:
            print(f"  have   {rel}")
        else:
            print(f"  fetch  {rel}", flush=True)
            fetch(url, path, digest)
        if is_zip:
            unzip(path)


# ---------- content checks ----------
def rows(path, **kw):
    with open(path, encoding="utf8", errors="replace", newline="") as f:
        return list(csv.reader(f, **kw))


def check_emobank(d, skip):
    r = rows(d / "emobank/emobank.csv")
    return [("header", r[0], ["id", "split", "V", "A", "D", "text"]), ("sentences", len(r) - 1, 10062)]


def check_emotify(d, skip):
    r = rows(d / "emotify/data.csv")
    out = [("annotation rows", len(r) - 1, 8407),
           ("has calmness column", "calmness" in [c.strip() for c in r[0]], True),
           ("tracks annotated", len({(x[0], x[1]) for x in r[1:]}), 400)]
    if EMOTIFY_AUDIO not in skip:
        for g in ("classical", "electronic", "pop", "rock"):
            out.append((f"{g} clips", len(list((d / "emotify" / g).glob("*.mp3"))), 100))
    return out


def check_merge(d, skip):
    out = []
    for variant, per_q in (("Complete", [600, 710, 621, 637]), ("Balanced", [600, 600, 600, 600])):
        base = d / "merge" / f"MERGE_Lyrics_{variant}"
        av = rows(base / f"merge_lyrics_{variant.lower()}_av_values.csv")
        meta = rows(base / f"merge_lyrics_{variant.lower()}_metadata.csv")
        out += [(f"{variant} lyrics per quadrant", [len(list((base / f"Q{i}").glob("*.txt"))) for i in "1234"], per_q),
                (f"{variant} label header", av[0], ["Song", "Arousal", "Valence"]),
                (f"{variant} label rows", len(av) - 1, sum(per_q)),
                (f"{variant} metadata rows", len(meta) - 1, sum(per_q)),
                (f"{variant} every label has a lyrics file",
                 all((base / m[1] / f"{m[0]}.txt").exists() for m in meta[1:]), True)]
    return out


def check_pmemo(d, skip):
    base = d / "pmemo/PMEmo2019"
    st = rows(base / "annotations/static_annotations.csv")
    labelled = {x[0] for x in st[1:]}
    lyrics = {p.stem for p in (base / "lyrics").glob("*.lrc")}
    return [("static label header", st[0], ["musicId", "Arousal(mean)", "Valence(mean)"]),
            ("songs with static labels", len(labelled), 767),
            ("chorus clips", len(list((base / "chorus").glob("*.mp3"))), 794),
            ("lyrics files", len(lyrics), 629),
            ("songs with both lyrics and labels", len(labelled & lyrics), 606)]


def check_nrc_vad(d, skip):
    r = rows(d / "lexicons/nrc_vad/NRC-VAD-Lexicon-v2.1/NRC-VAD-Lexicon-v2.1.txt", delimiter="\t", quoting=csv.QUOTE_NONE)
    return [("header", r[0], ["term", "valence", "arousal", "dominance"]), ("terms", len(r) - 1, 54801)]


def check_situnes(d, skip):
    base = d / "situnes"
    meta = rows(base / "music_metadata/music_info_withname.csv")
    s1, s2, s3 = (rows(base / f"Stage{i}/interactions.csv") for i in "123")
    return [("songs in metadata", len(meta) - 1, 936),
            ("metadata has title and artist", meta[0][-2:], ["music", "singer"]),
            ("listening records per stage", [len(s1) - 1, len(s2) - 1, len(s3) - 1], [600, 897, 509]),
            ("stage 2 has mood before and after",
             {"emo_pre_valence", "emo_pre_arousal", "emo_post_valence", "emo_post_arousal"} <= set(s2[0]), True)]


CHECKS = {"emobank": check_emobank, "emotify": check_emotify, "merge": check_merge,
          "pmemo": check_pmemo, "nrc_vad": check_nrc_vad, "situnes": check_situnes}


def verify_extracted(path):
    """Compare the analysis inputs with the verified archive, without re-extracting or writing."""
    dest = path.parent.resolve()
    ok = True
    with zipfile.ZipFile(path) as archive:
        for member in archive.infolist():
            if member.is_dir() or member.filename.startswith("__MACOSX/"):
                continue
            extracted = dest / member.filename
            if not extracted.resolve().is_relative_to(dest):
                raise RuntimeError(f"unsafe path in {path.name}: {member.filename}")
            try:
                with archive.open(member) as expected, extracted.open("rb") as actual:
                    while True:
                        chunk = expected.read(1 << 20)
                        if chunk != actual.read(1 << 20):
                            print(f"  FAIL   extracted file differs from pinned archive: {extracted}")
                            ok = False
                            break
                        if not chunk:
                            break
            except OSError as e:
                print(f"  FAIL   cannot verify extracted file {extracted}: {e}")
                ok = False
    return ok


def verify(name, data, skip):
    hashes_ok = True
    for rel, _, digest, _ in FILES[name]:
        if rel in skip:
            continue
        try:
            got = sha256(data / rel)
        except OSError as e:
            print(f"  FAIL   cannot check checksum for {rel}: {e}; re-run without --verify-only to fetch the pinned source")
            hashes_ok = False
            continue
        if got != digest:
            print(f"  FAIL   checksum mismatch for {rel}: expected {digest}, got {got}")
            hashes_ok = False
    if not hashes_ok:
        return False
    try:
        for rel, _, _, is_zip in FILES[name]:
            if is_zip and rel not in skip and not verify_extracted(data / rel):
                return False
        results = CHECKS[name](data, skip)
    except (OSError, IndexError, zipfile.BadZipFile, RuntimeError) as e:
        print(f"  FAIL   could not read {name}: {e}")
        return False
    ok = True
    for label, got, want in results:
        good = got == want
        ok &= good
        print(f"  {'ok  ' if good else 'FAIL'}   {label}: {got}" + ("" if good else f"  (expected {want})"))
    return ok


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data-dir", type=Path, default=ROOT / "data")
    ap.add_argument("--only", nargs="+", choices=list(FILES), default=list(FILES))
    ap.add_argument("--no-audio", action="store_true", help="skip the Emotify audio clips (363 MB)")
    ap.add_argument("--verify-only", action="store_true")
    args = ap.parse_args()
    skip = {EMOTIFY_AUDIO} if args.no_audio else set()

    failed = []
    for name in args.only:
        print(f"[{name}]")
        try:
            if not args.verify_only:
                download(name, args.data_dir, skip)
        except Exception as e:  # keep going so one unreachable host does not block the rest
            print(f"  FAIL   download error: {type(e).__name__}: {e}")
            failed.append(name)
            continue
        if not verify(name, args.data_dir, skip):
            failed.append(name)

    if failed:
        sys.exit(f"\nFAILED: {', '.join(failed)}")
    print(f"\nAll {len(args.only)} datasets present and verified in {args.data_dir}")


if __name__ == "__main__":
    main()
