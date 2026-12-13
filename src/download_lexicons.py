"""Create data/lexicons: download and unpack the NRC-VAD v2.1 lexicon. Standard library only.

Usage:  python src/download_lexicons.py [--data-dir DIR]

Result: DIR/lexicons/nrc_vad/NRC-VAD-Lexicon-v2.1/NRC-VAD-Lexicon-v2.1.txt  (plus the zip and the
        other files in the archive). Re-running is safe: a zip that is already there with the
        right checksum is not downloaded again.
Downloads with a different checksum are rejected before replacement or extraction.

This does the same as `python src/download_data.py --only nrc_vad`, as a stand-alone script.
AFINN and VADER need no download: their word lists come inside the `afinn` and `vaderSentiment`
packages. NRC-VAD is free for research use; see the README.txt inside the archive for its terms.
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
URL = "https://saifmohammad.com/WebDocs/Lexicons/NRC-VAD-Lexicon-v2.1.zip"
SHA256 = "8bcd04831ffda149f683f8d3091c76a3aee138ee3aa1924b67b50b9416d37df0"
N_TERMS = 54801


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data-dir", type=Path, default=ROOT / "data")
    args = ap.parse_args()

    folder = args.data_dir / "lexicons" / "nrc_vad"
    folder.mkdir(parents=True, exist_ok=True)                      # 1. create the directory
    archive = folder / "NRC-VAD-Lexicon-v2.1.zip"

    if archive.exists() and sha256(archive) == SHA256:             # 2. download, unless already there
        print(f"have   {archive}")
    else:
        print(f"fetch  {URL}")
        part = archive.with_name(archive.name + ".part")           # write to a temporary file first
        request = urllib.request.Request(URL, headers={"User-Agent": "Mozilla/5.0 (research data download script)"})
        try:
            with urllib.request.urlopen(request, timeout=120) as r, open(part, "wb") as f:
                shutil.copyfileobj(r, f, 1 << 20)
            got = sha256(part)                                    # 3. verify before replacing anything
            if got != SHA256:
                sys.exit(f"checksum mismatch: expected {SHA256}, got {got}; local archive preserved. "
                         "This study requires the pinned version; review any upstream update before changing the pin.")
            part.replace(archive)
        finally:
            part.unlink(missing_ok=True)

    dest = folder.resolve()                                        # 4. unzip next to the archive
    with zipfile.ZipFile(archive) as z:
        for name in z.namelist():
            if not (dest / name).resolve().is_relative_to(dest):
                sys.exit(f"unsafe path in the archive: {name}")
        z.extractall(dest, [n for n in z.namelist() if not n.startswith("__MACOSX/")])

    lexicon = folder / "NRC-VAD-Lexicon-v2.1" / "NRC-VAD-Lexicon-v2.1.txt"   # 5. check the content
    with open(lexicon, encoding="utf8", newline="") as f:
        rows = list(csv.reader(f, delimiter="\t", quoting=csv.QUOTE_NONE))
    ok = rows[0] == ["term", "valence", "arousal", "dominance"] and len(rows) - 1 == N_TERMS
    print(f"{'ok  ' if ok else 'FAIL'}   {len(rows) - 1} terms, header {rows[0]}")
    print(f"lexicon file: {lexicon}")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
