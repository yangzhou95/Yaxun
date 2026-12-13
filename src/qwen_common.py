"""Shared helpers for the Qwen analyses: lyric loading, hidden-state extraction, linear probes.

The model-dependent parts import torch/transformers lazily, so the analysis scripts that only read
cached embeddings run without them. Models are read from the local Hugging Face cache only.
"""
import os
import re
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import RidgeCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent.parent
EMB_DIR = ROOT / "data" / "qwen"            # git-ignored: representations of copyrighted lyrics
MODELS = {"qwen25-0.5b": "Qwen/Qwen2.5-0.5B-Instruct", "qwen3-8b": "Qwen/Qwen3-8B"}
MAX_TOKENS = 1024
ALPHAS = np.logspace(1, 5, 9)
TAG = re.compile(r"\[[^\]]*\]")


def clean_lines(text):
    """Same cleaning as lexicon_baselines.clean_lines: drop [Chorus]-style markers and empty lines."""
    lines = (TAG.sub(" ", ln).strip() for ln in text.splitlines())
    return [ln for ln in lines if ln]


def norm_text(s):
    return re.sub(r"[^a-z0-9]+", " ", str(s).lower()).strip()


def load_merge():
    """MERGE songs with labels, scores and cleaned lyric lines."""
    df = pd.read_csv(ROOT / "results" / "merge_complete_all_scores.csv")
    base = ROOT / "data" / "merge" / "MERGE_Lyrics_Complete"
    df["lines"] = [clean_lines((base / q / f"{s}.txt").read_text(encoding="utf8", errors="replace")) for s, q in zip(df.Song, df.Quadrant)]
    return df


def load_situnes_songs():
    """SiTunes songs that pass the English and lyric-match flags, with cleaned lyric lines."""
    s = pd.read_csv(ROOT / "results" / "situnes_song_scores.csv")
    s = s[s["english"] & s["lyric_match_valid"]].reset_index(drop=True)
    s["lines"] = [clean_lines((ROOT / "data" / "situnes" / "lyrics" / f"{i}.txt").read_text(encoding="utf8")) for i in s.item_id]
    return s


def merge_groups(df):
    """CV group per song: the artist, with songs that share identical lyrics merged into one group."""
    parent = {}

    def find(x):
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for artist, lines in zip(df.Artist, df.lines):
        parent[find("a:" + norm_text(artist))] = find("t:" + norm_text(" ".join(lines)))
    return np.array([find("a:" + norm_text(a)) for a in df.Artist])


# ---------- model ----------
def load_model(tag, causal=False):
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    import torch
    from transformers import AutoModel, AutoModelForCausalLM, AutoTokenizer
    name = MODELS[tag]
    tok = AutoTokenizer.from_pretrained(name)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    # float16 overflows in some Qwen layers; the small model runs in float32, larger ones in bfloat16
    dtype = torch.float32 if "0.5B" in name else torch.bfloat16
    cls = AutoModelForCausalLM if causal else AutoModel
    return tok, cls.from_pretrained(name, torch_dtype=dtype, device_map="cuda").eval()


def hidden_states(texts, tok, model, max_tokens=MAX_TOKENS):
    """Per-layer hidden states for a small batch: (list of [T, d] float32 tensors per layer, mask, encoding)."""
    import torch
    tok.padding_side = "right"
    enc = tok(texts, return_tensors="pt", padding=True, truncation=True, max_length=max_tokens).to(model.device)
    with torch.no_grad():
        hs = model(**enc, output_hidden_states=True).hidden_states
    return hs, enc


def embed(texts, tok, model, layers=None, batch_size=8, max_tokens=MAX_TOKENS):
    """Pooled hidden states. Returns mean [n, L, d], last-token [n, L, d], n_tokens [n], truncated [n], layers."""
    import torch
    mean, last, n_tok, trunc = [], [], [], []
    for i in range(0, len(texts), batch_size):
        batch = texts[i:i + batch_size]
        hs, enc = hidden_states(batch, tok, model, max_tokens)
        if layers is None:
            layers = list(range(len(hs)))
        m = enc["attention_mask"].unsqueeze(-1).float()
        n = enc["attention_mask"].sum(1)
        idx = (n - 1).view(-1, 1, 1)
        mean.append(torch.stack([(hs[l].float() * m).sum(1) / m.sum(1) for l in layers], 1).cpu().numpy())
        last.append(torch.stack([hs[l].float().gather(1, idx.expand(-1, 1, hs[l].shape[-1])).squeeze(1) for l in layers], 1).cpu().numpy())
        n_tok += n.cpu().tolist()
        full = [len(x) for x in tok(batch, truncation=False)["input_ids"]]
        trunc += [f > max_tokens for f in full]
    return (np.concatenate(mean).astype(np.float32), np.concatenate(last).astype(np.float32),
            np.array(n_tok), np.array(trunc), np.array(layers))


def load_embeddings(tag, dataset):
    z = np.load(EMB_DIR / tag / f"{dataset}.npz", allow_pickle=True)   # our own cache files
    out = {k: z[k] for k in z.files}
    out["ids"] = out["ids"].astype(str)
    return out


# ---------- probes ----------
def make_probe():
    return make_pipeline(StandardScaler(), RidgeCV(alphas=ALPHAS))


def fit_best_layer(E, y):
    """Fit one probe per layer on training data and keep the layer with the best leave-one-out score.
    E: [n, L, d]. Returns (layer index into E's layer axis, fitted probe)."""
    best = None
    for l in range(E.shape[1]):
        p = make_probe().fit(E[:, l], y)
        score = p[-1].best_score_          # leave-one-out negative MSE on the training data
        if best is None or score > best[0]:
            best = (score, l, p)
    return best[1], best[2]


def probe_direction(probe):
    """Rewrite a fitted StandardScaler+Ridge probe as  y = bias + w . x  on raw hidden states."""
    scaler, ridge = probe[0], probe[-1]
    w = ridge.coef_ / scaler.scale_
    return w, float(ridge.intercept_ - (w * scaler.mean_).sum())
