"""Zero-shot LLM ratings of valence, arousal and dominance for MERGE lyrics.

Usage:  python src/llm_vad.py --model MODEL [--variant Complete] [--limit N] [--workers 8]

Each song is one request. Ratings are cached in results/llm/<variant>_<model>.jsonl,
so the script can be stopped and re-run; songs already rated are skipped.
`--limit N` rates a fixed random sample stratified by quadrant (for a pilot).
"""
import argparse
import json
import re
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd
from openai import OpenAI

ROOT = Path(__file__).resolve().parent.parent
TAG = re.compile(r"\[[^\]]*\]")

SYSTEM = """You are an expert annotator of emotion in song lyrics.

Read the lyrics and rate the emotion they express as a whole, on three 1-9 scales:

- valence: how negative or positive the expressed emotion is.
  1 = extremely negative (miserable, despairing, hateful), 5 = neutral or evenly mixed, 9 = extremely positive (joyful, loving, content).
- arousal: how calm or activated the expressed emotion is.
  1 = extremely calm (sleepy, still, subdued), 5 = moderate, 9 = extremely activated (frantic, enraged, ecstatic, intense).
- dominance: how much control or power the voice of the lyrics has over the situation.
  1 = completely powerless (helpless, overwhelmed, submissive), 5 = neither, 9 = completely in control (powerful, confident, commanding).

Judge only the words. You cannot hear the music, so do not guess from the artist or genre.
Rate the emotion the lyrics express, not how good the lyrics are and not how a listener ought to feel.
Use the full range of each scale; decimals are allowed."""

# A reworded prompt with the dimensions in a different order, used only to test prompt sensitivity.
SYSTEM_V2 = """Below are the words of a song. Score the feeling that the words convey, taken as a whole, using three numbers from 1 to 9.

- dominance: 1 means the speaker is helpless, weak or at the mercy of events; 9 means the speaker is strong, assured and in charge; 5 is in between.
- arousal: 1 means very low energy (quiet, sleepy, resigned); 9 means very high energy (excited, furious, frenzied); 5 is in between.
- valence: 1 means very unpleasant (grief, hatred, despair); 9 means very pleasant (happiness, love, peace); 5 is neutral or balanced.

Base your scores on the text alone, since the music is not available to you. Do not use what you may know about the performer or style.
Score what the words express, not their quality and not what an audience should feel. Decimals are fine, and extreme scores are fine when deserved."""

PROMPTS = {"v1": SYSTEM, "v2": SYSTEM_V2}

SCHEMA = {
    "type": "json_schema",
    "json_schema": {
        "name": "vad_rating",
        "strict": True,
        "schema": {
            "type": "object",
            "properties": {
                "valence": {"type": "number"},
                "arousal": {"type": "number"},
                "dominance": {"type": "number"},
            },
            "required": ["valence", "arousal", "dominance"],
            "additionalProperties": False,
        },
    },
}


def load_songs(variant):
    base = ROOT / "data" / "merge" / f"MERGE_Lyrics_{variant}"
    meta = pd.read_csv(base / f"merge_lyrics_{variant.lower()}_metadata.csv", encoding="utf8", encoding_errors="replace")
    return base, meta[["Song", "Quadrant"]]


def read_lyrics(base, song, quad):
    text = (base / quad / f"{song}.txt").read_text(encoding="utf8", errors="replace")
    lines = (TAG.sub(" ", ln).strip() for ln in text.splitlines())
    return "\n".join(ln for ln in lines if ln)


def rate(client, model, effort, lyrics, system=SYSTEM):
    kwargs = {"reasoning_effort": effort} if effort else {}
    resp = client.chat.completions.create(
        model=model,
        messages=[{"role": "system", "content": system}, {"role": "user", "content": f"<lyrics>\n{lyrics}\n</lyrics>"}],
        response_format=SCHEMA,
        **kwargs,
    )
    choice = resp.choices[0]
    if choice.message.refusal or not choice.message.content:
        return {"error": f"refusal: {choice.message.refusal or choice.finish_reason}"}, resp.usage
    out = json.loads(choice.message.content)
    for k in ("valence", "arousal", "dominance"):
        if not 1 <= out[k] <= 9:
            return {"error": f"{k} out of range: {out[k]}"}, resp.usage
    return out, resp.usage


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--variant", default="Complete")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--effort", default="low", help="reasoning effort; pass '' to omit")
    ap.add_argument("--retry-errors", action="store_true")
    ap.add_argument("--prompt", choices=list(PROMPTS), default="v1")
    ap.add_argument("--tag", default="", help="suffix for the cache file, e.g. rep2, so repeat runs are kept apart")
    args = ap.parse_args()

    base, songs = load_songs(args.variant)
    if args.limit:
        per_q = max(1, args.limit // 4)
        songs = songs.groupby("Quadrant", group_keys=False).sample(n=per_q, random_state=0)

    out_dir = ROOT / "results" / "llm"
    out_dir.mkdir(parents=True, exist_ok=True)
    cache = out_dir / f"{args.variant.lower()}_{args.model}{'_' + args.tag if args.tag else ''}.jsonl"
    done = {}
    if cache.exists():
        for line in cache.read_text().splitlines():
            r = json.loads(line)
            done[r["Song"]] = r  # later lines win, so retried songs overwrite their errors
    skip = {s for s, r in done.items() if not (args.retry_errors and "error" in r)}
    todo = [(s, q) for s, q in songs.itertuples(index=False) if s not in skip]
    print(f"{len(songs)} songs selected, {len(songs) - len(todo)} already rated, {len(todo)} to do -> {cache}")

    client = OpenAI(max_retries=6, timeout=120)
    lock = threading.Lock()
    tot = {"in": 0, "out": 0, "err": 0}

    def work(song, quad):
        try:
            out, usage = rate(client, args.model, args.effort, read_lyrics(base, song, quad), PROMPTS[args.prompt])
        except Exception as e:  # recorded per song so one failure does not stop the run
            out, usage = {"error": f"{type(e).__name__}: {e}"[:300]}, None
        rec = {"Song": song, "model": args.model, **out}
        if usage:
            rec["input_tokens"], rec["output_tokens"] = usage.prompt_tokens, usage.completion_tokens
        with lock:
            with cache.open("a") as f:
                f.write(json.dumps(rec) + "\n")
            tot["in"] += rec.get("input_tokens", 0)
            tot["out"] += rec.get("output_tokens", 0)
            tot["err"] += "error" in rec

    with ThreadPoolExecutor(args.workers) as pool:
        futs = [pool.submit(work, s, q) for s, q in todo]
        for i, _ in enumerate(as_completed(futs), 1):
            if i % 200 == 0:
                print(f"  {i}/{len(todo)}  errors so far: {tot['err']}", flush=True)

    print(f"done: {len(todo)} requests, {tot['err']} errors, {tot['in']:,} input tokens, {tot['out']:,} output tokens")


if __name__ == "__main__":
    main()
