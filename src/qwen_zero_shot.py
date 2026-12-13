"""Track 1b: zero-shot valence/arousal/dominance ratings of MERGE lyrics from a local Qwen model.

Usage:  python src/qwen_zero_shot.py --model qwen25-0.5b
Uses the same instructions as the GPT-5.5 ratings (llm_vad.SYSTEM). The API version enforced a JSON
schema; a local model cannot, so one line asking for a JSON object is added to the user message and the
reply is parsed. Greedy decoding, thinking mode off, lyrics cut at 1024 tokens.
Ratings are cached in results/llm/merge_<model>_zeroshot.jsonl (re-running skips songs already rated).
Output: results/qwen_merge_zero_shot_<model>.csv (Pearson r with MERGE labels, bootstrap interval).
Needs torch + transformers and a GPU; the model is read from the local Hugging Face cache.
"""
import argparse
import json
import re

import numpy as np
import pandas as pd

import qwen_common as qc
from llm_vad import SYSTEM

ASK = '\n\nAnswer with only a JSON object in this form: {"valence": number, "arousal": number, "dominance": number}'
KEYS = ("valence", "arousal", "dominance")


def parse(reply):
    """The three ratings from a model reply, or None if any is missing or outside 1-9."""
    out = {}
    for k in KEYS:
        m = re.search(rf'"?{k}"?\s*[:=]\s*(-?\d+(?:\.\d+)?)', reply, re.IGNORECASE)
        if not m or not 1 <= float(m.group(1)) <= 9:
            return None
        out[k] = float(m.group(1))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--model", choices=list(qc.MODELS), required=True)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--limit", type=int, default=None, help="rate only the first N songs (for a quick check)")
    args = ap.parse_args()

    df = qc.load_merge()
    cache = qc.ROOT / "results" / "llm" / f"merge_{args.model}_zeroshot.jsonl"
    done = {}
    if cache.exists():
        done = {r["Song"]: r for r in map(json.loads, cache.read_text().splitlines()) if r}
    todo = [i for i in range(len(df))[:args.limit] if df.Song.iloc[i] not in done]
    if todo:
        import torch
        tok, model = qc.load_model(args.model, causal=True)
        tok.padding_side = "left"
        with open(cache, "a") as f:
            for b in range(0, len(todo), args.batch_size):
                idx = todo[b:b + args.batch_size]
                prompts = []
                for i in idx:
                    ids = tok("\n".join(df["lines"].iloc[i]), add_special_tokens=False)["input_ids"][:qc.MAX_TOKENS]
                    msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": f"<lyrics>\n{tok.decode(ids)}\n</lyrics>{ASK}"}]
                    try:
                        prompts.append(tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False))
                    except TypeError:
                        prompts.append(tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True))
                enc = tok(prompts, return_tensors="pt", padding=True).to(model.device)
                with torch.no_grad():
                    gen = model.generate(**enc, max_new_tokens=48, do_sample=False, pad_token_id=tok.pad_token_id)
                for i, g in zip(idx, gen):
                    reply = tok.decode(g[enc["input_ids"].shape[1]:], skip_special_tokens=True)
                    r = parse(reply) or {"error": reply[:200]}
                    done[df.Song.iloc[i]] = {"Song": df.Song.iloc[i], "model": qc.MODELS[args.model], **r}
                    f.write(json.dumps(done[df.Song.iloc[i]]) + "\n")
                f.flush()
                if (b // args.batch_size) % 40 == 0:
                    print(f"{b + len(idx)} / {len(todo)}", flush=True)

    rated = df[["Song", "merge_valence", "merge_arousal"]].merge(pd.DataFrame(done.values()), on="Song", how="inner")
    ok = rated.dropna(subset=["valence"]) if "valence" in rated else rated.iloc[:0]
    print(f"{args.model}: {len(ok)} of {len(rated)} songs have a usable rating")
    rng, rows = np.random.default_rng(0), []
    for dim in ("valence", "arousal"):
        x, y = ok[dim].to_numpy(float), ok[f"merge_{dim}"].to_numpy(float)
        boot = [np.corrcoef(x[i], y[i])[0, 1] for i in rng.integers(0, len(y), (2000, len(y)))]
        rows.append({"model": args.model, "dimension": dim, "n": len(ok), "unusable_replies": len(rated) - len(ok),
                     "pearson_r": np.corrcoef(x, y)[0, 1], "ci_low": np.percentile(boot, 2.5), "ci_high": np.percentile(boot, 97.5),
                     "distinct_values": int(ok[dim].nunique())})
    out = pd.DataFrame(rows)
    out.to_csv(qc.ROOT / "results" / f"qwen_merge_zero_shot_{args.model}.csv", index=False, float_format="%.4f")
    print(out.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
