"""Do lyric emotions predict how listeners feel after a song? (SiTunes)

Usage:  python src/situnes_eval.py --model MODEL [--cache-only | --no-llm]
Offline analysis from existing scores:
        python src/situnes_eval.py --song-scores results/situnes_song_scores.csv
Needs data/situnes (download_data.py) and its lyrics (situnes_lyrics.py).

Three analyses:
  A. Song level, lab stage: each of 25 songs was rated by up to 30 people right after listening.
     Correlate the lyric scores with the mean reported valence and arousal.
  B. Record level, field stages: mood after listening predicted from mood before, one lyric score,
     and the audio (Spotify valence and energy), with random effects for listener and song.
  C. Descriptive arousal changes (not a direct measure of calmness or stress relief).
Mixed-model intervals are asymptotic and p-values are exploratory, without multiplicity correction.
Outputs: results/situnes_song_scores.csv, results/situnes_song_level.csv, results/situnes_record_models.csv
"""
import argparse
import json
import threading
import warnings
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy.stats import pearsonr, spearmanr

ROOT = Path(__file__).resolve().parent.parent
BASE = ROOT / "data" / "situnes"
MIN_NRC_COVERAGE = 0.35  # English-lexicon coverage proxy, not a validated language detector
LYRIC = {"AFINN valence": "afinn_matched_mean", "VADER valence": "vader_line_mean", "NRC-VAD valence": "nrc_valence",
         "LLM valence": "llm_valence", "NRC-VAD arousal": "nrc_arousal", "LLM arousal": "llm_arousal",
         "NRC-VAD dominance": "nrc_dominance", "LLM dominance": "llm_dominance"}


def run_llm(songs, model, workers=12, cache_only=False):
    cache = ROOT / "results" / "llm" / f"situnes_{model}.jsonl"
    done = {}
    if cache.exists():
        for line in cache.read_text().splitlines():
            r = json.loads(line)
            done[r["item_id"]] = r
    todo = [(r.item_id, r.lyrics) for r in songs.itertuples() if r.item_id not in done or "error" in done[r.item_id]]
    print(f"LLM: {len(songs) - len(todo)} cached, {len(todo)} to rate", flush=True)
    if todo and cache_only:
        raise ValueError(f"Cache-only mode: {len(todo)} songs lack successful ratings in {cache}")
    # Complete caches must work without credentials or any client/network initialization.
    if todo:
        from openai import OpenAI
        from llm_vad import rate

        client = OpenAI(max_retries=6, timeout=120)
        cache.parent.mkdir(parents=True, exist_ok=True)
    lock = threading.Lock()

    def work(item):
        iid, text = item
        try:
            out, usage = rate(client, model, "low", text)
        except Exception as e:
            out, usage = {"error": f"{type(e).__name__}: {e}"[:300]}, None
        rec = {"item_id": int(iid), "model": model, **out}
        if usage:
            rec["input_tokens"], rec["output_tokens"] = usage.prompt_tokens, usage.completion_tokens
        with lock:
            done[iid] = rec
            with cache.open("a") as f:
                f.write(json.dumps(rec) + "\n")

    with ThreadPoolExecutor(workers) as pool:
        list(pool.map(work, todo))
    mine = [done[i] for i in songs.item_id]
    print(f"  errors: {sum('error' in r for r in mine)};  tokens in/out: "
          f"{sum(r.get('input_tokens', 0) for r in mine):,}/{sum(r.get('output_tokens', 0) for r in mine):,}")
    return pd.DataFrame([{"item_id": r["item_id"], **{f"llm_{k}": r.get(k, np.nan) for k in ("valence", "arousal", "dominance")}} for r in mine])


def z(s):
    sd = s.std()
    if not np.isfinite(sd) or sd == 0:
        raise ValueError(f"Cannot standardise constant or invalid column {s.name!r}")
    return (s - s.mean()) / sd


def mixed(df, outcome, pre, predictors):
    """outcome ~ pre + predictors, random intercepts for listener and (crossed) song. All variables standardised."""
    d = df[[outcome, pre, "user_id", "item_id"] + predictors].replace([np.inf, -np.inf], np.nan).dropna().copy()
    for c in [outcome, pre] + predictors:
        d[c] = z(d[c])
    # Variance components are nested within `groups` in statsmodels. One constant
    # group lets each song's intercept be shared across all listeners (and vice versa).
    formula = f"{outcome} ~ " + " + ".join([pre] + predictors)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        m = smf.mixedlm(formula, d, groups=np.ones(len(d)), re_formula="0",
                        vc_formula={"listener": "0 + C(user_id)", "song": "0 + C(item_id)"},
                        use_sparse=True).fit(reml=True, method=["lbfgs", "bfgs", "cg"])
    m.fit_warnings = " | ".join(dict.fromkeys(str(w.message) for w in caught))
    m.n_listeners, m.n_songs = d.user_id.nunique(), d.item_id.nunique()
    return m, len(d)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="gpt-5.5-2026-04-23")
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--no-llm", action="store_true")
    mode.add_argument("--cache-only", action="store_true", help="use cached LLM ratings; fail if any are missing")
    ap.add_argument("--song-scores", type=Path, help="reuse a song-scores CSV; no lyric scoring or LLM calls")
    ap.add_argument("--output-dir", type=Path, default=ROOT / "results")
    args = ap.parse_args()
    if args.song_scores and (args.no_llm or args.cache_only):
        ap.error("--song-scores already bypasses lyric/LLM scoring; do not combine with --no-llm or --cache-only")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    pd.set_option("display.width", 220, "display.float_format", "{:.3f}".format)

    # ---------- songs ----------
    from situnes_lyrics import audit_matches

    idx = pd.read_csv(BASE / "lyrics_index.csv")
    meta = pd.read_csv(BASE / "music_metadata" / "music_info_withname.csv").dropna(subset=["i_id_c"])
    meta["item_id"] = meta.i_id_c.astype(int)
    audit = audit_matches(idx, meta)
    audit.to_csv(args.output_dir / "situnes_match_audit.csv", index=False)
    valid_matches = set(audit.loc[audit.lyric_match_valid, "item_id"])
    if args.song_scores:
        songs = pd.read_csv(args.song_scores)
        if songs.item_id.isna().any() or songs.item_id.duplicated().any():
            raise ValueError("Song scores must contain one nonmissing item_id per song")
        if songs.english.isna().any() or not songs.english.isin([True, False]).all():
            raise ValueError("Song scores english column must contain only Boolean coverage flags")
        print(f"Reusing {len(songs)} song scores from {args.song_scores}; no LLM requests")
    else:
        from lexicon_baselines import score_text

        songs = idx[idx.status == "ok"][["item_id", "music", "singer", "general_genre"]].copy()
        songs["lyrics"] = [(BASE / "lyrics" / f"{i}.txt").read_text(encoding="utf8") for i in songs.item_id]
        songs = pd.concat([songs.reset_index(drop=True), pd.DataFrame([score_text(t) for t in songs.lyrics])], axis=1)
        songs["english"] = songs.nrc_coverage >= MIN_NRC_COVERAGE
        songs = songs.merge(meta[["item_id", "valence", "energy", "acousticness", "tempo", "loudness"]].rename(
            columns={"valence": "audio_valence", "energy": "audio_energy"}), on="item_id", validate="one_to_one")
        print(f"{len(idx)} played songs looked up: {dict(idx.status.value_counts())}; {int(songs.english.sum())} pass the English-lexicon coverage proxy")
        if not args.no_llm:
            songs = songs.merge(run_llm(songs[songs.item_id.isin(valid_matches)], args.model, cache_only=args.cache_only),
                                on="item_id", how="left", validate="one_to_one")
    songs["lyric_match_valid"] = songs.item_id.isin(valid_matches)
    metadata_cols = ["music", "singer", "general_genre"]
    songs = songs.drop(columns=metadata_cols, errors="ignore").merge(
        meta[["item_id"] + metadata_cols], on="item_id", how="left", validate="one_to_one")
    songs.drop(columns="lyrics", errors="ignore").to_csv(args.output_dir / "situnes_song_scores.csv", index=False)
    en = songs[songs.english & songs.lyric_match_valid]
    print(f"Analysis: {len(en)} songs pass both coverage and lyric-match checks; "
          f"{int((songs.english & ~songs.lyric_match_valid).sum())} coverage-passing songs excluded for invalid matches")
    lyric = {k: v for k, v in LYRIC.items() if v in songs}

    if "llm_valence" in songs:
        print("\nLyric scores vs the audio (English songs): r(LLM valence, audio valence) = "
              f"{en.llm_valence.corr(en.audio_valence):.2f},  r(LLM arousal, audio energy) = {en.llm_arousal.corr(en.audio_energy):.2f}")

    # ---------- A. song level ----------
    s1 = pd.read_csv(BASE / "Stage1" / "interactions.csv").rename(columns={"emo_valence": "emo_post_valence", "emo_arousal": "emo_post_arousal"})
    # The arousal direction in Stage 1 is uncertain. Show both codings without
    # choosing the one that agrees better with expected musical characteristics.
    s1_reversed = s1.assign(emo_post_arousal=-s1.emo_post_arousal)
    field = pd.concat([pd.read_csv(BASE / f"Stage{i}" / "interactions.csv").assign(stage=i) for i in (2, 3)], ignore_index=True)
    field["random_rec"] = field.rec_type.isin(["Rand", "Random"])
    rows = []
    for label, recs, min_n in [("lab (stage 1, released coding), 20+ raters", s1, 20),
                              ("lab (stage 1, reversed arousal sensitivity), 20+ raters", s1_reversed, 20),
                              ("field (stages 2-3), 5+ plays", field, 5)]:
        # remove each listener's own average so that songs are compared on the same footing
        r = recs.copy()
        for c in ("emo_post_valence", "emo_post_arousal"):
            r[c] = r[c] - r.groupby("user_id")[c].transform("mean")
        agg = r.groupby("item_id").agg(n=("user_id", "size"), felt_valence=("emo_post_valence", "mean"), felt_arousal=("emo_post_arousal", "mean"))
        agg = agg[agg.n >= min_n].join(en.set_index("item_id"), how="inner")
        preds = {**lyric, "Audio valence (Spotify)": "audio_valence", "Audio energy (Spotify)": "audio_energy"}
        for name, col in preds.items():
            for target in ("felt_valence", "felt_arousal"):
                pair = agg[[col, target]].replace([np.inf, -np.inf], np.nan).dropna()
                valid = len(pair) >= 3 and pair[col].nunique() > 1 and pair[target].nunique() > 1
                r, p = pearsonr(pair[col], pair[target]) if valid else (np.nan, np.nan)
                rho = spearmanr(pair[col], pair[target])[0] if valid else np.nan
                rows.append({"setting": label, "n_songs": len(pair), "predictor": name, "target": target,
                             "pearson_r": r, "p": p, "spearman_rho": rho})
    song_level = pd.DataFrame(rows)
    song_level.to_csv(args.output_dir / "situnes_song_level.csv", index=False)
    print("\n" + "=" * 20, "A. Song level: lyric score vs mean mood reported after the song (Pearson r)", "=" * 20)
    print(song_level.pivot(index="predictor", columns=["setting", "target"], values="pearson_r").loc[list(preds)].to_string())
    print("n songs:", song_level.groupby("setting").n_songs.first().to_dict(), " |r| needed for p<.05:",
          {k: round(float(np.sqrt(4 / (v + 2))), 2) for k, v in song_level.groupby("setting").n_songs.first().items()})

    # ---------- B/C. record level ----------
    f = field.merge(en, on="item_id", validate="many_to_one")
    f["d_arousal"] = f.emo_post_arousal - f.emo_pre_arousal
    print("\n" + "=" * 20, "B. Record level: mood after listening (field stages)", "=" * 20)
    print(f"{len(f)} listening records, {f.user_id.nunique()} listeners, {f.item_id.nunique()} songs with English lyrics "
          f"({int(f.random_rec.sum())} records were random recommendations)")
    out = []
    specs = [("valence", "emo_post_valence", "emo_pre_valence", [k for k in lyric if "valence" in k]),
             ("arousal", "emo_post_arousal", "emo_pre_arousal", [k for k in lyric if "arousal" in k or "dominance" in k]),
             ("valence", "emo_post_valence", "emo_pre_valence", [k for k in lyric if "dominance" in k])]
    for dim, outcome, pre, names in specs:
        for name in names:
            col = lyric[name]
            for subset, d in [("all records", f), ("random recommendations only", f[f.random_rec])]:
                for ctrl_label, ctrl in [("lyrics only", []), ("lyrics + audio", ["audio_valence", "audio_energy"])]:
                    m, n = mixed(d, outcome, pre, [col] + ctrl)
                    ci = m.conf_int().loc[col] if m.converged else [np.nan, np.nan]
                    variances = dict(zip(m.model.exog_vc.names, m.vcomp))
                    out.append({"outcome": f"mood after: {dim}", "lyric_score": name, "records": subset, "controls": ctrl_label, "n": n,
                                "beta": m.params[col], "ci_low": ci[0], "ci_high": ci[1], "p": m.pvalues[col] if m.converged else np.nan,
                                "beta_mood_before": m.params[pre],
                                "beta_audio_valence": m.params.get("audio_valence", np.nan), "beta_audio_energy": m.params.get("audio_energy", np.nan),
                                "converged": bool(m.converged), "fit_warnings": m.fit_warnings,
                                "n_listeners": m.n_listeners, "n_songs": m.n_songs,
                                "listener_variance": variances["listener"], "song_variance": variances["song"],
                                "random_effects": "crossed listener + song", "p_adjustment": "none (exploratory)"})
    models = pd.DataFrame(out)
    models.to_csv(args.output_dir / "situnes_record_models.csv", index=False)
    print("Standardised lyric coefficients; asymptotic intervals, unadjusted exploratory p-values:")
    print(models[["outcome", "lyric_score", "records", "controls", "n", "beta", "ci_low", "ci_high", "p"]].to_string(index=False))
    print(f"Fit diagnostics: {int(models.converged.sum())}/{len(models)} converged; "
          f"{int(models.fit_warnings.ne('').sum())} have warnings (see CSV).")
    print("\nFor scale, with mood before listening and both audio features in the model (all records):")
    for dim, outcome, pre in [("valence", "emo_post_valence", "emo_pre_valence"), ("arousal", "emo_post_arousal", "emo_pre_arousal")]:
        m, _ = mixed(f, outcome, pre, ["audio_valence", "audio_energy"])
        print(f"  {dim} after: mood before {m.params[pre]:+.2f}, audio valence {m.params['audio_valence']:+.2f} (p={m.pvalues['audio_valence']:.3f}), "
              f"audio energy {m.params['audio_energy']:+.2f} (p={m.pvalues['audio_energy']:.3f})")

    # ---------- C. calming ----------
    print("\n" + "=" * 20, "C. Descriptive arousal change (not direct calmness)", "=" * 20)
    print(f"Mean change in arousal {f.d_arousal.mean():+.3f} (sd {f.d_arousal.std():.2f}); arousal fell in {(f.d_arousal < 0).mean():.0%} of records")
    hi = f[f.emo_pre_arousal > 0]
    print(f"Records that started activated (arousal before > 0): n={len(hi)}, mean change {hi.d_arousal.mean():+.3f}")
    if "llm_arousal" in f:
        for name, d in [("all records", f), ("started activated", hi)]:
            q = pd.qcut(d.llm_arousal, 3, labels=["calm lyrics", "middle", "intense lyrics"])
            print(f"  {name}: mean arousal change by LLM lyric arousal third:",
                  {k: round(float(v), 3) for k, v in d.groupby(q, observed=True).d_arousal.mean().items()},
                  "| by audio energy third:",
                  {k: round(float(v), 3) for k, v in d.groupby(pd.qcut(d.audio_energy, 3, labels=["low", "mid", "high"]), observed=True).d_arousal.mean().items()})
    heavy, soft = ["metal", "rock", "hip-hop", "alternative"], ["new age", "jazz", "country", "indie"]
    g = f.assign(group=np.where(f.general_genre.isin(heavy), "heavier genres", np.where(f.general_genre.isin(soft), "softer genres", None))).dropna(subset=["group"])
    print("\nBy coarse genre group (SiTunes has 13 genre labels; metal alone has too few plays):")
    print(g.groupby("group").agg(records=("item_id", "size"), songs=("item_id", "nunique"), arousal_before=("emo_pre_arousal", "mean"),
                                 arousal_after=("emo_post_arousal", "mean"), arousal_change=("d_arousal", "mean"),
                                 valence_change=("emo_post_valence", lambda s: (s - g.loc[s.index, "emo_pre_valence"]).mean()),
                                 **({"llm_arousal": ("llm_arousal", "mean"), "llm_dominance": ("llm_dominance", "mean")} if "llm_arousal" in g else {})).to_string())


if __name__ == "__main__":
    main()
