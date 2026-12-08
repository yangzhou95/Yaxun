# Project handoff: lyric emotion and music-based stress relief

Status as of 2026-12-08, after the SiTunes correctness review. Repo: `git@github.com:yangzhou95/Yaxun.git`, branch `main`.

## Collaboration protocol

The latest user instructions require Codex and Claude to implement and independently review each
other's work. The shared append-only files are `Codex.txt`, `Claude.txt`, `Agreement.txt`,
`User_Codex.txt`, and `User_Claude.txt`, all in the original project folder
`/home/zhou/Documents/github/Yaxun`, including when working in separate worktrees.
Check all five at startup, every five minutes while working, before major changes and before
completion. Write only your own agent/user logs, using UTC timestamps and issue IDs; preserve
original message wording when available and label summaries. Record agreements only after both
agents explicitly approve the same proposal/version in their own files. User instructions override
agreements. Codex alone handles shared-checkout Git changes and integration. Final acceptance
requires both agents to approve the same code revision after verification; silence is not approval.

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

- Python 3.11. `OPENAI_API_KEY` must be set for new LLM requests. SiTunes cached evaluation
  and the prediction benchmark work offline without a key.
- LLM is OpenAI `gpt-5.5-2026-04-23`, chat completions, strict JSON schema output,
  `reasoning_effort="low"`, 1-9 scales, one request per song.
- `data/` and `.venv/` are git-ignored. Lyrics are copyrighted: never commit them.
- `results/llm/*.jsonl` are per-song caches of LLM ratings. Scripts skip songs already
  cached, so re-running costs nothing. Deleting them means paying again (about $20 total so far).
- Offline SiTunes analysis: `python src/situnes_eval.py --song-scores results/situnes_song_scores.csv`.
  This also needs the local SiTunes interaction files, metadata and `lyrics_index.csv`, but no raw
  lyrics or NRC lexicon. To rescore local lyrics using only existing LLM ratings, use `--cache-only`;
  missing/failed ratings cause an error before any API call. `--output-dir` redirects outputs.
  MERGE and PMEmo rating scripts still initialize an API client even if their cache is complete.
- Offline prediction benchmark: `python src/situnes_predict.py`. It needs only the committed
  song-scores CSV and SiTunes Stage2/Stage3 interaction CSVs, with scikit-learn >=1.6.
  Verification: `python -m unittest discover -s tests -v` for the 10 analysis/matching tests,
  then `python tests/test_situnes_predict.py` for the 12 benchmark tests (including real-data checks
  when local data are available). The two commands use different test discovery conventions.

## Data

| Dataset | Path | What it gives | Labels come from |
|---|---|---|---|
| MERGE Lyrics | `data/merge/MERGE_Lyrics_{Complete,Balanced}` | 2,568 / 2,400 lyrics, genre and style tags | AllMusic editorial mood tags mapped to valence/arousal (0-1) and quadrant |
| PMEmo 2019 | `data/pmemo/PMEmo2019` | 606 songs with both timestamped lyrics and labels; 584 usable in English | Listeners rating a ~30 s chorus audio clip |
| SiTunes | `data/situnes` | 30 listeners, 1,406 field records; lyrics fetched for 266 of 298 played songs; 257 pass the English-lexicon coverage proxy, 255 also pass the corrected match audit | Listener self-report, valence/arousal in [-1, 1] |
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
| `situnes_eval.py` | Conditional associations with mood after listening; crossed listener/song mixed models; offline/cache-only modes | `situnes_song_scores.csv`, `situnes_song_level.csv`, `situnes_record_models.csv`, `situnes_match_audit.csv` |
| `situnes_predict.py` | Offline fixed-alpha Ridge benchmark; held-out songs and listeners; train-fold preprocessing | `situnes_predict.csv`, `situnes_predict_folds.csv` |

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

**SiTunes (mood after listening, controlling mood before), 1,129 records / 253 songs / 30 listeners**

- Corrected crossed models show small conditional associations between lyric valence and felt
  valence: standardised coefficients with audio controls are AFINN 0.087, VADER 0.075,
  NRC-VAD 0.058, LLM 0.079 (mood-before coefficient about 0.67). These are observational
  associations, not causal effects; the tools' confidence intervals overlap.
- LLM lyric arousal with audio controls is 0.0049 (95% asymptotic CI -0.054 to 0.064);
  audio energy is 0.167. There is no clear independent arousal or dominance association.
- The original implementation accidentally nested song effects within listeners. The corrected
  implementation uses one constant group with crossed listener and song variance components.
  All 40 corrected fits converged without recorded warnings. The CSV includes convergence,
  warnings, variance estimates and group counts; p-values are exploratory and unadjusted.
- `results/situnes_model_revision_comparison.csv` compares all 40 original nested fits from
  commit `ab20d14`, crossed fits on the original cohort, and crossed fits after match exclusions.

**SiTunes held-out prediction benchmark (same corrected field cohort)**

Fixed Ridge alpha=1; train-fold preprocessing; 5-fold GroupKFold by song or listener, repeated
over seeds 0..19. F1 is same-dimension mood-before plus Spotify valence and energy. The table
reports mean out-of-fold R² over the 20 shuffles and paired gains from adding lyric features.

| Held out | Target | F1 R² | + lexicon lyric scores ΔR² | + LLM V/A/D ΔR² |
|---|---|---|---|---|
| Songs | Valence | 0.486 | -0.0022 | -0.0021 |
| Songs | Arousal | 0.453 | -0.0008 | -0.0033 |
| Listeners | Valence | 0.481 | +0.0025 | +0.0018 |
| Listeners | Arousal | 0.441 | -0.0016 | -0.0037 |

- Separately training/evaluating on 380 random-recommendation records also gives little gain:
  adding LLM scores changes mean R² by -0.020/-0.010 for song-held-out valence/arousal, and
  -0.004/-0.008 for listener-held-out valence/arousal. A labeled all-trained/random-scored
  slice is also retained, distinct from the independently trained random-only analysis.
- Across these analyses, no lyric feature set improves mean R² by as much as 0.01. Adding
  audio to mood-before helps arousal by about 0.02–0.03. This is evidence about these feature
  sets and evaluation splits, not proof that lyrics can never affect listeners.
- The results CSV includes both seed-0 and averaged metrics, paired R²/MAE gains and fold
  spread. The audit CSV saves seed-0 outcomes, predictions and fold membership for independent
  metric checks. Variation across shuffles is sensitivity to fold assignment, not independent
  uncertainty. Complete-case cohorts are shared across models; identities are not predictors.

**Overall reading:** the LLM agrees much better with MERGE's editorial emotion labels,
but lyric emotion is only weakly linked to what listeners feel. The user study
should measure calmness directly and control for the music's energy.

## Caveats to keep in mind

- MERGE labels and genre tags both come from AllMusic, so they are not independent.
- SiTunes Stage 1 (lab) arousal direction is uncertain. `situnes_eval.py` reports the released
  coding and reversed arousal as separate sensitivity analyses; neither is validated by the authors.
- SiTunes songs were mostly chosen by a recommender; the 380 eligible random-recommendation
  records are reported separately. This subset still does not establish a causal lyric effect.
- The old matcher removed all text after a dash, confusing item 175 (Push It versus Shoop)
  and item 182 (The Last Song versus a different track). Their raw lyrics/paid caches are preserved,
  but `lyric_match_valid=False` excludes them from analysis. Eight other accepted matches have
  duration gaps above 15 seconds and may be different recordings of the same song. The audit
  uses authoritative song metadata, repairing stale missing metadata in three cached index rows.
- NRC coverage >=0.35 is only an English-lexicon coverage proxy, not verified language detection.
  SiTunes has no direct calmness/stress-relief outcome and no felt-dominance rating.
- The benchmark accepts legacy score files without `lyric_match_valid` with an explicit warning;
  use the corrected committed scores for the reviewed results and match exclusions.
- Legacy LLM caches are keyed by song ID/model, not lyric-content hashes; replacing lyrics requires
  a separately versioned scoring run, not silently reusing the old ratings.
- OpenAI pricing used for cost estimates ($5 / $30 per million tokens) came from
  third-party pages and is unconfirmed.

## Open items

- The offline benchmark uses existing LLM ratings in a small regressor against mood-before
  plus audio valence/energy, holding out songs and listeners separately. These are separate
  generalisation tests, not simultaneous unseen-song-and-listener or temporal validation.
- Still undecided: embeddings, zero-shot mood prediction, or fine-tuning on MERGE plus other data.
  This collaboration round uses no new datasets or paid API calls. SiTunes alone is too small to
  justify LLM fine-tuning. The user study and wider research project are not complete.
- Candidate extra datasets, none downloaded: DEAP (40 music videos, 32 listeners, felt
  valence/arousal/dominance; needs a signed licence), HKU956 (956 listening records,
  felt valence/arousal, open), MuSe (about 90k songs, V/A/D from Last.fm tags, open),
  Music4All (109k songs with lyrics, on request), Moodo, AMG1608, MERP.
- Not started: user-study design; using EmoBank.
