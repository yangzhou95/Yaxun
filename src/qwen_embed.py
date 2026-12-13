"""Extract and cache Qwen hidden-state representations of the MERGE and SiTunes lyrics.

Usage:  python src/qwen_embed.py --model qwen25-0.5b [--layer-step 1]
        python src/qwen_embed.py --model qwen3-8b --layer-step 3

Needs torch + transformers and a GPU (conda env nlp312 on the development machine). The model is read
from the local Hugging Face cache; nothing is downloaded and no API is called.
Output (git-ignored, derived from copyrighted lyrics): data/qwen/<model>/{merge,situnes}.npz with
  mean, last   [songs, layers, hidden]  mean-pooled and last-token hidden states (float32)
  n_tokens, truncated, layers, ids
Lyrics are cleaned as for the lexicons, given to the model without any prompt, and cut at 1024 tokens.
"""
import argparse

import numpy as np

import qwen_common as qc


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--model", choices=list(qc.MODELS), required=True)
    ap.add_argument("--layer-step", type=int, default=1, help="keep every n-th layer (plus the last) to save disk")
    ap.add_argument("--batch-size", type=int, default=8)
    args = ap.parse_args()

    out = qc.EMB_DIR / args.model
    out.mkdir(parents=True, exist_ok=True)
    tok, model = qc.load_model(args.model)
    n_layers = model.config.num_hidden_layers + 1                      # + the embedding layer
    layers = sorted(set(range(0, n_layers, args.layer_step)) | {n_layers - 1})
    for name, df, id_col in [("merge", qc.load_merge(), "Song"), ("situnes", qc.load_situnes_songs(), "item_id")]:
        texts = ["\n".join(lines) for lines in df["lines"]]
        mean, last, n_tok, trunc, lay = qc.embed(texts, tok, model, layers, args.batch_size)
        assert np.isfinite(mean).all() and np.isfinite(last).all(), "non-finite hidden states"
        np.savez(out / f"{name}.npz", mean=mean, last=last, n_tokens=n_tok, truncated=trunc, layers=lay,
                 ids=np.array(df[id_col].astype(str).tolist()))
        print(f"{args.model} {name}: {mean.shape}, {int(trunc.sum())} of {len(trunc)} songs truncated at {qc.MAX_TOKENS} tokens")


if __name__ == "__main__":
    main()
