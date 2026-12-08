"""Do lyric emotions predict how listeners feel after a song? (SiTunes)

Usage:  python src/situnes_eval.py --model MODEL [--no-llm]
Needs data/situnes (download_data.py) and its lyrics (situnes_lyrics.py).

Three analyses:
  A. Song level, lab stage: each of 25 songs was rated by up to 30 people right after listening.
     Correlate the lyric scores with the mean reported valence and arousal.
  B. Record level, field stages: mood after listening predicted from mood before, one lyric score,
     and the audio (Spotify valence and energy), with random effects for listener and song.
  C. Calming: the same model for the change in arousal, plus lyric dominance.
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

from lexicon_baselines import score_text
from llm_vad import rate

ROOT = Path(__file__).resolve().parent.parent
BASE = ROOT / "data" / "situnes"
MIN_NRC_COVERAGE = 0.35  # below this the lyrics are not English, so the English lexicons cannot score them
LYRIC = {"AFINN valence": "afinn_matched_mean", "VADER valence": "vader_line_mean", "NRC-VAD valence": "nrc_valence",
         "LLM valence": "llm_valence", "NRC-VAD arousal": "nrc_arousal", "LLM arousal": "llm_arousal",
         "NRC-VAD dominance": "nrc_dominance", "LLM dominance": "llm_dominance"}


def run_llm(songs, model, workers=12):
    from openai import OpenAI

    cache = ROOT / "results" / "llm" / f"situnes_{model}.jsonl"
    cache.parent.mkdir(parents=True, exist_ok=True)
    done = {}
    if cache.exists():
        for line in cache.read_text().splitlines():
            r = json.loads(line)
            done[r["item_id"]] = r
    todo = [(r.item_id, r.lyrics) for r in songs.itertuples() if r.item_id not in done or "error" in done[r.item_id]]
    print(f"LLM: {len(songs) - len(todo)} cached, {len(todo)} to rate", flush=True)
    client, lock = OpenAI(max_retries=6, timeout=120), threading.Lock()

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
    return (s - s.mean()) / s.std()


def mixed(df, outcome, pre, predictors):
    """outcome ~ pre + predictors, random intercepts for listener and (crossed) song. All variables standardised."""
    d = df[[outcome, pre, "user_id", "item_id"] + predictors].dropna().copy()
    for c in [outcome, pre] + predictors:
        d[c] = z(d[c])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m = smf.mixedlm(f"{outcome} ~ {pre} + " + " + ".join(predictors), d, groups="user_id", re_formula="1",
                        vc_formula={"song": "0 + C(item_id)"}).fit(reml=True)
    return m, len(d)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="gpt-5.5-2026-04-23")
    ap.add_argument("--no-llm", action="store_true")
    args = ap.parse_args()
    pd.set_option("display.width", 220, "display.float_format", "{:.3f}".format)

    # ---------- songs ----------
    idx = pd.read_csv(BASE / "lyrics_index.csv")
    songs = idx[idx.status == "ok"][["item_id", "music", "singer", "general_genre"]].copy()
    songs["lyrics"] = [(BASE / "lyrics" / f"{i}.txt").read_text(encoding="utf8") for i in songs.item_id]
    songs = pd.concat([songs.reset_index(drop=True), pd.DataFrame([score_text(t) for t in songs.lyrics])], axis=1)
    songs["english"] = songs.nrc_coverage >= MIN_NRC_COVERAGE
    meta = pd.read_csv(BASE / "music_metadata" / "music_info_withname.csv").dropna(subset=["i_id_c"])
    meta["item_id"] = meta.i_id_c.astype(int)
    songs = songs.merge(meta[["item_id", "valence", "energy", "acousticness", "tempo", "loudness"]].rename(
        columns={"valence": "audio_valence", "energy": "audio_energy"}), on="item_id")
    print(f"{len(idx)} played songs looked up: {dict(idx.status.value_counts())}; {int(songs.english.sum())} have English lyrics")
    if not args.no_llm:
        songs = songs.merge(run_llm(songs, args.model), on="item_id", how="left")
    songs.drop(columns="lyrics").to_csv(ROOT / "results" / "situnes_song_scores.csv", index=False)
    en = songs[songs.english]
    lyric = {k: v for k, v in LYRIC.items() if v in songs}

    if "llm_valence" in songs:
        print("\nLyric scores vs the audio (English songs): r(LLM valence, audio valence) = "
              f"{en.llm_valence.corr(en.audio_valence):.2f},  r(LLM arousal, audio energy) = {en.llm_arousal.corr(en.audio_energy):.2f}")

    # ---------- A. song level ----------
    s1 = pd.read_csv(BASE / "Stage1" / "interactions.csv").rename(columns={"emo_valence": "emo_post_valence", "emo_arousal": "emo_post_arousal"})
    # Stage 1 arousal appears to be reverse-coded in the released file: the loudest rock and metal tracks
    # (Soundgarden, Rise Against, Metallica) have the lowest mean arousal and quiet ambient tracks the highest,
    # the opposite of stages 2-3. It is flipped here; this is our inference, not documented by the authors.
    s1["emo_post_arousal"] = -s1["emo_post_arousal"]
    field = pd.concat([pd.read_csv(BASE / f"Stage{i}" / "interactions.csv").assign(stage=i) for i in (2, 3)], ignore_index=True)
    field["random_rec"] = field.rec_type.isin(["Rand", "Random"])
    rows = []
    for label, recs, min_n in [("lab (stage 1, arousal sign flipped), 20+ raters", s1, 20), ("field (stages 2-3), 5+ plays", field, 5)]:
        # remove each listener's own average so that songs are compared on the same footing
        r = recs.copy()
        for c in ("emo_post_valence", "emo_post_arousal"):
            r[c] = r[c] - r.groupby("user_id")[c].transform("mean")
        agg = r.groupby("item_id").agg(n=("user_id", "size"), felt_valence=("emo_post_valence", "mean"), felt_arousal=("emo_post_arousal", "mean"))
        agg = agg[agg.n >= min_n].join(en.set_index("item_id"), how="inner")
        preds = {**lyric, "Audio valence (Spotify)": "audio_valence", "Audio energy (Spotify)": "audio_energy"}
        for name, col in preds.items():
            for target in ("felt_valence", "felt_arousal"):
                rows.append({"setting": label, "n_songs": len(agg), "predictor": name, "target": target,
                             "pearson_r": pearsonr(agg[col], agg[target])[0], "p": pearsonr(agg[col], agg[target])[1],
                             "spearman_rho": spearmanr(agg[col], agg[target])[0]})
    song_level = pd.DataFrame(rows)
    song_level.to_csv(ROOT / "results" / "situnes_song_level.csv", index=False)
    print("\n" + "=" * 20, "A. Song level: lyric score vs mean mood reported after the song (Pearson r)", "=" * 20)
    print(song_level.pivot(index="predictor", columns=["setting", "target"], values="pearson_r").loc[list(preds)].to_string())
    print("n songs:", song_level.groupby("setting").n_songs.first().to_dict(), " |r| needed for p<.05:",
          {k: round(float(np.sqrt(4 / (v + 2))), 2) for k, v in song_level.groupby("setting").n_songs.first().items()})

    # ---------- B/C. record level ----------
    f = field.merge(en, on="item_id")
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
                    ci = m.conf_int().loc[col]
                    out.append({"outcome": f"mood after: {dim}", "lyric_score": name, "records": subset, "controls": ctrl_label, "n": n,
                                "beta": m.params[col], "ci_low": ci[0], "ci_high": ci[1], "p": m.pvalues[col],
                                "beta_mood_before": m.params[pre],
                                "beta_audio_valence": m.params.get("audio_valence", np.nan), "beta_audio_energy": m.params.get("audio_energy", np.nan)})
    models = pd.DataFrame(out)
    models.to_csv(ROOT / "results" / "situnes_record_models.csv", index=False)
    print("Standardised coefficient of the lyric score (mood before listening always controlled):")
    print(models[["outcome", "lyric_score", "records", "controls", "n", "beta", "ci_low", "ci_high", "p"]].to_string(index=False))
    print("\nFor scale, with mood before listening and both audio features in the model (all records):")
    for dim, outcome, pre in [("valence", "emo_post_valence", "emo_pre_valence"), ("arousal", "emo_post_arousal", "emo_pre_arousal")]:
        m, _ = mixed(f, outcome, pre, ["audio_valence", "audio_energy"])
        print(f"  {dim} after: mood before {m.params[pre]:+.2f}, audio valence {m.params['audio_valence']:+.2f} (p={m.pvalues['audio_valence']:.3f}), "
              f"audio energy {m.params['audio_energy']:+.2f} (p={m.pvalues['audio_energy']:.3f})")

    # ---------- C. calming ----------
    print("\n" + "=" * 20, "C. Calming: who ends up calmer?", "=" * 20)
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
