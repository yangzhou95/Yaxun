# SiTunes files used by this project

Unmodified copies of files from the SiTunes dataset by Jiayu Li et al.
(https://github.com/JiayuLi-997/SiTunes_dataset, commit `aea53feca9ba092406b5b95a3976dba0b44c568f`),
included so the analysis can be re-run without downloading. All rights remain with the dataset authors;
cite their paper when using the data. `python src/download_data.py --only situnes` fetches and
checksums the same files.

- `Stage1/`, `Stage2/`, `Stage3/`, `music_metadata/`: from SiTunes.
- `lyrics_index.csv`: made by `src/situnes_lyrics.py`; which songs were matched on LRCLIB (no lyric text).
- `lyrics/`: not in the repository. Lyrics are copyrighted; run `python src/situnes_lyrics.py` to fetch them locally.
