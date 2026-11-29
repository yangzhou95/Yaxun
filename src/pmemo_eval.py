"""Replicate the lexicon-vs-LLM comparison on PMEmo, whose labels are human listener ratings.

Usage:  python src/pmemo_eval.py --model MODEL [--no-llm]

PMEmo's valence/arousal ratings are for a ~30 s chorus clip, while the lyrics file covers the
whole song. Each tool is therefore scored on two versions of the text:
  chorus  only the lyric lines whose timestamps fall inside the rated clip
  full    the whole song
Outputs: results/pmemo_scores.csv, results/pmemo_eval.csv, and LLM caches in results/llm/.
"""
import argparse
import json
import re
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr

from lexicon_baselines import TOKEN, score_text
from llm_vad import rate

ROOT = Path(__file__).resolve().parent.parent
P = ROOT / "data" / "pmemo" / "PMEmo2019"
STAMP = re.compile(r"\[(\d+):(\d+(?:\.\d+)?)\]")
TAG = re.compile(r"\[[^\]]*\]")
MIN_CHORUS_WORDS = 10


def mmss(s):
    m, sec = s.split(":")
    return int(m) * 60 + float(sec)


def parse_lrc(path):
    """Return [(seconds or None, text)] for every non-empty lyric line."""
    out = []
    for ln in path.read_text(encoding="utf8", errors="replace").splitlines():
        stamps = [int(m) * 60 + float(s) for m, s in STAMP.findall(ln)]
        text = TAG.sub(" ", ln).strip()
        if text:
            out += [(t, text) for t in stamps] or [(None, text)]
    return out


def build_texts():
    meta = pd.read_csv(P / "metadata.csv").merge(pd.read_csv(P / "annotations" / "static_annotations.csv"), on="musicId")
    meta = meta.rename(columns={"Arousal(mean)": "arousal", "Valence(mean)": "valence"})
    rows = []
    for r in meta.itertuples():
        f = P / "lyrics" / f"{r.musicId}.lrc"
        if not f.exists():
            continue
        lines = parse_lrc(f)
        start, end = mmss(r.chorus_start_time), mmss(r.chorus_end_time)
        timed = sorted((t, x) for t, x in lines if t is not None)
        # A line is sung until the next line starts, so keep lines that overlap the clip.
        chorus = [x for i, (t, x) in enumerate(timed)
                  if t < end and (timed[i + 1][0] if i + 1 < len(timed) else t + 5) > start]
        full = "\n".join(x for _, x in (timed or lines))
        rows.append({"musicId": r.musicId, "title": r.title, "artist": r.artist, "valence": r.valence, "arousal": r.arousal,
                     "full": full, "chorus": "\n".join(chorus),
                     "non_ascii": np.mean([ord(c) > 127 for c in full]) if full else 1.0})
    df = pd.DataFrame(rows)
    df["chorus_words"] = df["chorus"].str.lower().map(lambda t: len(TOKEN.findall(t)))
    df["full_words"] = df["full"].str.lower().map(lambda t: len(TOKEN.findall(t)))
    return df


def run_llm(df, col, model, workers=12):
    from openai import OpenAI

    cache = ROOT / "results" / "llm" / f"pmemo_{col}_{model}.jsonl"
    cache.parent.mkdir(parents=True, exist_ok=True)
    done = {}
    if cache.exists():
        for line in cache.read_text().splitlines():
            r = json.loads(line)
            done[r["musicId"]] = r
    todo = [(r.musicId, getattr(r, col)) for r in df.itertuples() if r.musicId not in done]
    print(f"LLM on {col} text: {len(df) - len(todo)} cached, {len(todo)} to rate", flush=True)
    client, lock = OpenAI(max_retries=6, timeout=120), threading.Lock()

    def work(item):
        mid, text = item
        try:
            out, usage = rate(client, model, "low", text)
        except Exception as e:
            out, usage = {"error": f"{type(e).__name__}: {e}"[:300]}, None
        rec = {"musicId": int(mid), "model": model, **out}
        if usage:
            rec["input_tokens"], rec["output_tokens"] = usage.prompt_tokens, usage.completion_tokens
        with lock:
            done[mid] = rec
            with cache.open("a") as f:
                f.write(json.dumps(rec) + "\n")

    with ThreadPoolExecutor(workers) as pool:
        list(pool.map(work, todo))
    errs = sum("error" in r for r in done.values())
    toks = sum(r.get("input_tokens", 0) for r in done.values()), sum(r.get("output_tokens", 0) for r in done.values())
    print(f"  errors: {errs};  tokens in/out: {toks[0]:,}/{toks[1]:,}")
    return pd.DataFrame([{"musicId": m, **{f"llm_{k}_{col}": r.get(k, np.nan) for k in ("valence", "arousal", "dominance")}}
                         for m, r in done.items()])


def boot_ci(x, y, n=2000, seed=0):
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(x), size=(n, len(x)))
    return np.percentile([pearsonr(x[i], y[i])[0] for i in idx], [2.5, 97.5])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="gpt-5.5-2026-04-23")
    ap.add_argument("--no-llm", action="store_true")
    args = ap.parse_args()

    df = build_texts()
    n0 = len(df)
    df = df[(df["non_ascii"] <= 0.2) & (df["chorus_words"] >= MIN_CHORUS_WORDS)].reset_index(drop=True)
    print(f"{n0} songs with lyrics and labels; {len(df)} kept (English, chorus text of {MIN_CHORUS_WORDS}+ words)")
    print(f"Median words: chorus {int(df.chorus_words.median())}, full song {int(df.full_words.median())}\n")

    for col in ("chorus", "full"):
        sc = pd.DataFrame([score_text(t) for t in df[col]]).add_suffix(f"_{col}")
        df = pd.concat([df, sc], axis=1)
        if not args.no_llm:
            df = df.merge(run_llm(df, col, args.model), on="musicId", how="left")
    df.drop(columns=["full", "chorus"]).to_csv(ROOT / "results" / "pmemo_scores.csv", index=False)

    tools = [("AFINN", "afinn_matched_mean", "valence"), ("VADER", "vader_line_mean", "valence"),
             ("NRC-VAD", "nrc_valence", "valence"), ("LLM", "llm_valence", "valence"),
             ("NRC-VAD", "nrc_arousal", "arousal"), ("LLM", "llm_arousal", "arousal")]
    out = []
    for col in ("chorus", "full"):
        for name, score, target in tools:
            c = f"{score}_{col}"
            if c not in df:
                continue
            d = df[[c, target]].dropna()
            x, y = d[c].to_numpy(), d[target].to_numpy()
            lo, hi = boot_ci(x, y)
            out.append({"text": col, "tool": name, "target": target, "n": len(d), "pearson_r": pearsonr(x, y)[0],
                        "ci_low": lo, "ci_high": hi, "spearman_rho": spearmanr(x, y)[0],
                        # labels are skewed, so split both score and label at their medians
                        "acc_median_split": ((x > np.median(x)) == (y > np.median(y))).mean()})
    out = pd.DataFrame(out)
    out.to_csv(ROOT / "results" / "pmemo_eval.csv", index=False)
    pd.set_option("display.width", 200, "display.float_format", "{:.3f}".format)
    print("\n" + out.to_string(index=False))

    if not args.no_llm:
        print("\nLLM chorus vs full-song ratings (Pearson r):",
              {k: round(df[f"llm_{k}_chorus"].corr(df[f"llm_{k}_full"]), 3) for k in ("valence", "arousal", "dominance")})
        # The labels' valence and arousal are strongly correlated; show how much of each score is cross-dimension.
        print(f"Label valence-arousal correlation in this subset: r = {df.valence.corr(df.arousal):.2f}")
        print("LLM chorus rating vs the *other* label:  valence->arousal r = "
              f"{df.llm_valence_chorus.corr(df.arousal):.2f},  arousal->valence r = {df.llm_arousal_chorus.corr(df.valence):.2f}")


if __name__ == "__main__":
    main()
