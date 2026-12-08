# Project handoff: lyric emotion and music-based stress relief

Status as of 2026-12-08. Repo: `git@github.com:yangzhou95/Yaxun.git`, branch `main`.

## What the project is

A research study on whether the emotion in song lyrics relates to music's calming or
stress-relieving effect. The draft has three parts:

1. Compare dictionary tools (AFINN, VADER, NRC-VAD) with an LLM at rating the valence,
   arousal and dominance of lyrics.
2. Profile genres, especially "heavy" (metal, punk, hardcore rap) versus "soothing"
   (soft rock, folk, vocal jazz, new age) music, on those three dimensions.
3. A small user study on calmness (not designed yet).

Scales: valence = negative to positive, arousal = calm to activated, dominance = powerless
to in control. Quadrants: Q1 positive/high arousal, Q2 negative/high, Q3 negative/low,
Q4 positive/low.

## Setup

```
python -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt
python src/download_data.py          # all datasets into ./data (about 2.6 GB), checksum-verified
python src/situnes_lyrics.py         # fetches SiTunes lyrics from lrclib.net into data/situnes/lyrics
```

- Python 3.11. `OPENAI_API_KEY` must be set for any LLM step.
- LLM is OpenAI `gpt-5.5-2026-04-23`, chat completions, strict JSON schema output,
  `reasoning_effort="low"`, 1-9 scales, one request per song.
- `data/` and `.venv/` are git-ignored. Lyrics are copyrighted: never commit them.
- `results/llm/*.jsonl` are per-song caches of LLM ratings. Scripts skip songs already
  cached, so re-running costs nothing. Deleting them means paying again (about $20 total so far).

## Data

| Dataset | Path | What it gives | Labels come from |
|---|---|---|---|
| MERGE Lyrics | `data/merge/MERGE_Lyrics_{Complete,Balanced}` | 2,568 / 2,400 lyrics, genre and style tags | AllMusic editorial mood tags mapped to valence/arousal (0-1) and quadrant |
| PMEmo 2019 | `data/pmemo/PMEmo2019` | 606 songs with both timestamped lyrics and labels; 584 usable in English | Listeners rating a ~30 s chorus audio clip |
| SiTunes | `data/situnes` | 30 listeners, 1,406 field records with mood before and after each song; lyrics fetched for 266 of 298 played songs (257 English) | Listener self-report, valence/arousal in [-1, 1] |
| Emotify | `data/emotify` | 400 clips, 8,407 listener ratings incl. calmness; no lyrics | Listener self-report |
| EmoBank | `data/emobank` | 10,062 sentences with V/A/D; not used yet | Reader annotation |
| NRC-VAD v2.1 | `data/lexicons/nrc_vad` | 54,801 terms, scores in -1..1 | |

## Code (`src/`)

| Script | Purpose | Main outputs in `results/` |
|---|---|---|
| `download_data.py` | Download and verify all datasets (`--only`, `--verify-only`, `--no-audio`) | |
| `lexicon_baselines.py` | AFINN, VADER, NRC-VAD on MERGE; exposes `score_text(text)` | `merge_<variant>_lexicon_scores.csv`, `_lexicon_eval.csv` |
| `llm_vad.py` | LLM ratings of MERGE; exposes `rate(client, model, effort, lyrics, system)`; `--limit`, `--tag`, `--prompt v1\|v2` | `llm/complete_<model>[_tag].jsonl` |
| `compare_llm_lexicons.py` | Joins lexicon and LLM scores, evaluates against MERGE | `merge_complete_all_scores.csv`, `merge_complete_llm_vs_lexicons.csv` |
| `genre_analysis.py` | Within-genre validity; genre profiles; heavy vs soothing | `genre_within_eval.csv`, `genre_profiles.csv`, `heavy_vs_soothing.csv` |
| `llm_stability.py` | Repeat-run and reworded-prompt agreement (240 songs) | `llm_stability.csv` |
| `pmemo_eval.py` | Same comparison on PMEmo, chorus text and full text | `pmemo_scores.csv`, `pmemo_eval.csv` |
| `situnes_lyrics.py` | Fetch lyrics for played SiTunes songs | `data/situnes/lyrics_index.csv` |
| `situnes_eval.py` | Do lyric scores predict mood after listening? Mixed models | `situnes_song_scores.csv`, `situnes_song_level.csv`, `situnes_record_models.csv` |

`notebooks/eda.ipynb` is an executed exploratory notebook over the first four datasets.

Scoring conventions: VADER uses the mean compound score over lines (the whole-document
score saturates); AFINN uses the mean over matched words; NRC-VAD uses greedy longest
match up to 4-grams, no lemmatisation. NRC-VAD's natural zero cut is badly calibrated for
lyrics, so binary accuracy is reported with median cuts as well.

## Findings so far

**MERGE (labels from editorial tags), Pearson r with labels, all 2,568 songs**

| Tool | Valence | Arousal |
|---|---|---|
| AFINN | 0.55 | n/a |
| VADER | 0.49 | n/a |
| NRC-VAD | 0.54 | 0.34 |
| LLM | 0.79 | 0.62 |

- Four-quadrant accuracy (median cuts): LLM 74%, NRC-VAD 52%.
- The LLM's lead holds inside every one of the 9 main genres (pooled within-genre r:
  valence 0.76 vs 0.51, arousal 0.50 vs 0.22), so it is not a genre-vocabulary artefact.
- Heavy (750 songs) vs soothing (691): LLM valence 2.7 vs 5.9, arousal 7.5 vs 5.0,
  dominance 5.5 vs 5.1. Among negative lyrics only, heavy lyrics are more dominant
  (5.2 vs 3.5). Hardcore/gangsta rap is the high-dominance outlier (7.3); metal (5.1)
  and punk (4.8) are near the midpoint. NRC-VAD shows no dominance difference.
- LLM stability: repeat-run agreement (ICC) 0.99 on all three dimensions; reworded
  prompt 0.975 or higher. One run per song is enough.

**PMEmo (labels from listeners hearing the audio), 584 songs, chorus text**

- LLM valence r = 0.28, arousal 0.16; AFINN valence 0.20; NRC-VAD arousal -0.01.
- Using the full song text is slightly better than the chorus cut (LLM valence 0.33).
- Ranking replicates, level does not: lyrics say little about audio-based ratings.

**SiTunes (mood after listening, controlling mood before), 1,131 records**

- Lyric valence has a small independent effect on felt valence (standardised
  coefficient 0.05-0.09; mood before is 0.66). AFINN is nominally strongest; the LLM is
  not better than the lexicons here.
- Lyric arousal has no effect on felt arousal once audio energy is controlled (LLM
  0.10 alone, 0.01 with audio energy; audio energy 0.17).
- Lyric dominance predicts nothing.

**Overall reading:** the LLM is much better at reading the emotion expressed in lyric
text, but lyric emotion is only weakly linked to what listeners feel. The user study
should measure calmness directly and control for the music's energy.

## Caveats to keep in mind

- MERGE labels and genre tags both come from AllMusic, so they are not independent.
- SiTunes Stage 1 (lab) arousal appears reverse-coded in the released file; `situnes_eval.py`
  flips it. This is our inference, not documented by the dataset authors.
- SiTunes songs were mostly chosen by a recommender; the 382 random-recommendation
  records are the cleaner subset and are reported separately.
- OpenAI pricing used for cost estimates ($5 / $30 per million tokens) came from
  third-party pages and is unconfirmed.

## Open items

- Uncommitted at time of writing: `src/situnes_lyrics.py`, `src/situnes_eval.py`, the
  SiTunes results files, and edits to `src/download_data.py` and `requirements.txt`.
- Under discussion, not started: building a model on top of an LLM and validating on
  SiTunes. Options were (a) LLM embeddings or ratings as features in a small regressor,
  (b) a zero-shot LLM given lyrics plus mood before, (c) fine-tuning an open model on
  MERGE (plus MuSe or Music4All) and testing on SiTunes. SiTunes alone is too small to
  fine-tune on. Any model must be compared with a baseline of mood-before plus audio
  energy, using held-out songs and held-out listeners.
- Candidate extra datasets, none downloaded: DEAP (40 music videos, 32 listeners, felt
  valence/arousal/dominance; needs a signed licence), HKU956 (956 listening records,
  felt valence/arousal, open), MuSe (about 90k songs, V/A/D from Last.fm tags, open),
  Music4All (109k songs with lyrics, on request), Moodo, AMG1608, MERP.
- Not started: user-study design; using EmoBank.
