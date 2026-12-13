"""Track 1c: which lyric lines move a Qwen emotion probe, and is that attribution faithful?

Two stages, because the model needs torch (conda env nlp312) and the lexicons need afinn/vaderSentiment:
  python src/qwen_attribution.py --model qwen25-0.5b            # GPU stage: decomposition, deletion test, contrasts
  python src/qwen_attribution.py --model qwen25-0.5b --lexicon  # CPU stage: agreement with lexicons, contrast summary

What is computed (specification frozen in Claude.txt CL-025)
  Decomposition. A mean-pooled linear probe is exactly  prediction = mean over tokens of s_t,  with
  s_t = bias + w . h_t  (scaling and intercept folded into w and bias). A line's contribution is
  sum over its tokens of (s_t - average label) / number of tokens; contributions add up to
  prediction - average label. This decomposes the probe output. Hidden states mix information from
  earlier tokens, so it does not by itself show which words caused the prediction.
  Deletion test (faithfulness). For held-out songs (probe and layer fitted on the other folds), delete the
  20% of lines with the most positive contribution, the 20% with the most negative, and random line sets
  matched on line count and token count; re-run the model on what is left. Expected: prediction falls,
  rises, and stays about the same. Random sets are not matched on position or repetition.
  Contrasts. Invented stanzas that differ only by negation or by context, scored by the probe and,
  in the --lexicon stage, by AFINN, VADER and NRC-VAD.
Outputs
  results/qwen_deletion_test_<model>.csv     one row per song x dimension (no lyric text)
  results/qwen_contrasts_<model>.csv         the invented contrast pairs with all scores
  results/qwen_attribution_summary_<model>.csv
  data/qwen/<model>/line_scores.csv          per-line scores by line index (git-ignored)
"""
import argparse

import numpy as np
import pandas as pd
from scipy.stats import spearmanr, wilcoxon

import qwen_common as qc
from qwen_probe import DIMS, outer_folds

PER_FOLD, MIN_LINES, SHARE, N_RANDOM = 60, 10, 0.2, 3

POSITIVE = ["happy", "glad", "proud", "hopeful", "safe", "loved", "free", "strong", "alive", "joyful", "lucky", "peaceful"]
NEGATIVE = ["sad", "lonely", "afraid", "broken", "angry", "lost", "empty", "hurt", "ashamed", "hopeless", "weak", "miserable"]
PLAIN = "Tonight I feel {w}\nI feel {w} when the morning comes\nEverybody knows I am {w}\nAnd I will be {w} tomorrow"
NEGATED = "Tonight I don't feel {w}\nI never feel {w} when the morning comes\nEverybody knows I am not {w}\nAnd I will not be {w} tomorrow"
CONTEXT = [  # (pleasant context, unpleasant context); the emotional key words are shared
    ("I cried all night because you came back home to me", "I cried all night because you walked away from me"),
    ("My heart is on fire, dancing with you until the sunrise", "My house is on fire, and everything I own is burning down"),
    ("I am falling for you, deeper every single day", "I am falling apart, deeper every single day"),
    ("You left me breathless with the sweetest kiss", "You left me breathless with your hands around my throat"),
    ("These tears are for the day our baby girl was born", "These tears are for the day our baby girl was buried"),
    ("I can't stop shaking, they just called my name as the winner", "I can't stop shaking, they just called to say you died"),
    ("You killed it on that stage tonight, the crowd was screaming", "You killed him on that street tonight, the crowd was screaming"),
    ("I miss you, but I will hold you again this Friday", "I miss you, and I will never hold you again"),
    ("It hurts so good when we laugh until we cannot breathe", "It hurts so bad when we fight until we cannot speak"),
    ("The storm is over now and the sun is on my face", "The storm is coming now and the dark is on my face"),
    ("I am not afraid anymore, your love has made me brave", "I am so afraid tonight, your love has made me weak"),
    ("Nothing can break us, we are stronger than before", "Nothing can save us, we are weaker than before"),
]


def contrast_pairs():
    rows = [{"type": "negation of a positive word", "text_a": PLAIN.format(w=w), "text_b": NEGATED.format(w=w), "expected": "a > b"} for w in POSITIVE]
    rows += [{"type": "negation of a negative word", "text_a": PLAIN.format(w=w), "text_b": NEGATED.format(w=w), "expected": "a < b"} for w in NEGATIVE]
    rows += [{"type": "same key words, opposite context", "text_a": a, "text_b": b, "expected": "a > b"} for a, b in CONTEXT]
    return pd.DataFrame(rows)


# ---------- GPU stage ----------
def gpu_stage(tag):
    import torch
    rng = np.random.default_rng(0)
    df = qc.load_merge()
    folds = outer_folds(qc.merge_groups(df))
    z = qc.load_embeddings(tag, "merge")
    tok, model = qc.load_model(tag)
    dev = model.device

    def as_probe(layer_idx, probe):
        w, b = qc.probe_direction(probe)
        return int(z["layers"][layer_idx]), torch.tensor(w, dtype=torch.float32, device=dev), b

    def token_scores(text, probes):
        """s_t for every token of one text, per dimension, plus each token's line index."""
        enc = tok(text, return_offsets_mapping=True, truncation=True, max_length=qc.MAX_TOKENS)
        starts = np.cumsum([0] + [len(ln) + 1 for ln in text.split("\n")])[:-1]
        line_of = np.searchsorted(starts, [a for a, _ in enc["offset_mapping"]], side="right") - 1
        hs, _ = qc.hidden_states([text], tok, model)
        return {d: (hs[l][0].float() @ w + b).cpu().numpy() for d, (l, w, b) in probes.items()}, line_of

    def predict(texts, probes, batch=8):
        out = {d: [] for d in probes}
        for i in range(0, len(texts), batch):
            hs, enc = qc.hidden_states(texts[i:i + batch], tok, model)
            m = enc["attention_mask"].unsqueeze(-1).float()
            for d, (l, w, b) in probes.items():
                out[d] += (((hs[l].float() * m).sum(1) / m.sum(1)) @ w + b).cpu().tolist()
        return {d: np.array(v) for d, v in out.items()}

    rows, line_rows = [], []
    for k, (tr, te) in enumerate(folds):
        probes, ybar = {}, {}
        for dim, col in DIMS.items():
            y = df[col].to_numpy(float)
            li, p = qc.fit_best_layer(z["mean"][tr], y[tr])
            probes[dim], ybar[dim] = as_probe(li, p), float(y[tr].mean())
            if k == 0:                                         # the live model must reproduce the cached-embedding prediction
                live = predict(["\n".join(df["lines"].iloc[i]) for i in te[:8]], {dim: probes[dim]})[dim]
                assert np.allclose(live, p.predict(z["mean"][te[:8], li]), atol=2e-2), "live and cached predictions differ"
        ok = [i for i in te if not z["truncated"][i] and len(df["lines"].iloc[i]) >= MIN_LINES]
        for i in rng.choice(ok, min(PER_FOLD, len(ok)), replace=False):
            lines = df["lines"].iloc[i]
            s, line_of = token_scores("\n".join(lines), probes)
            n_tok = np.bincount(line_of, minlength=len(lines))
            n_del = max(1, round(SHARE * len(lines)))
            texts, plan = [], []
            for dim in DIMS:
                contrib = np.bincount(line_of, weights=s[dim] - ybar[dim], minlength=len(lines)) / len(line_of)
                order = np.argsort(contrib)
                for kind, drop in [("positive", order[-n_del:]), ("negative", order[:n_del])]:
                    sets = [("top", drop)]
                    for _ in range(N_RANDOM):                  # random lines, same count, closest token count out of 100 tries
                        cands = [rng.choice(len(lines), n_del, replace=False) for _ in range(100)]
                        sets.append(("random", min(cands, key=lambda c: abs(n_tok[c].sum() - n_tok[drop].sum()))))
                    for which, d in sets:
                        keep = np.setdiff1d(np.arange(len(lines)), d)
                        texts.append("\n".join(lines[j] for j in keep))
                        plan.append((dim, kind, which, float(s[dim][np.isin(line_of, keep)].mean() - s[dim].mean()), int(n_tok[d].sum())))
                for j in range(len(lines)):
                    if n_tok[j]:
                        line_rows.append({"Song": df.Song.iloc[i], "dimension": dim, "line": j, "n_tokens": int(n_tok[j]),
                                          "line_score": float(s[dim][line_of == j].mean()), "contribution": float(contrib[j])})
            pred = predict(texts, probes)
            for dim in DIMS:
                r = {"Song": df.Song.iloc[i], "fold": k, "dimension": dim, "n_lines": len(lines), "lines_deleted": n_del,
                     "prediction": float(s[dim].mean()), "label": float(df[DIMS[dim]].iloc[i])}
                for kind in ("positive", "negative"):
                    sel = [(j, p) for j, p in enumerate(plan) if p[0] == dim and p[1] == kind]
                    top = [(j, p) for j, p in sel if p[2] == "top"][0]
                    rnd = [(j, p) for j, p in sel if p[2] == "random"]
                    r[f"delta_delete_{kind}"] = float(pred[dim][top[0]] - s[dim].mean())
                    r[f"delta_linear_{kind}"] = top[1][3]                       # what the decomposition predicts if context did not matter
                    r[f"delta_random_matched_to_{kind}"] = float(np.mean([pred[dim][j] - s[dim].mean() for j, _ in rnd]))
                    r[f"tokens_deleted_{kind}"] = top[1][4]
                    r[f"tokens_deleted_random_{kind}"] = float(np.mean([p[4] for _, p in rnd]))
                rows.append(r)
        print(f"fold {k}: {len(rows) // 2} songs done", flush=True)

    res = pd.DataFrame(rows)
    res.to_csv(qc.ROOT / "results" / f"qwen_deletion_test_{tag}.csv", index=False, float_format="%.5f")
    pd.DataFrame(line_rows).to_csv(qc.EMB_DIR / tag / "line_scores.csv", index=False, float_format="%.5f")

    # contrasts on invented text, with probes fitted on all of MERGE
    final = {dim: as_probe(*qc.fit_best_layer(z["mean"], df[col].to_numpy(float))) for dim, col in DIMS.items()}
    pairs = contrast_pairs()
    for side in ("a", "b"):
        p = predict(pairs[f"text_{side}"].tolist(), final)
        pairs[f"qwen_valence_{side}"], pairs[f"qwen_arousal_{side}"] = p["valence"], p["arousal"]
    pairs.to_csv(qc.ROOT / "results" / f"qwen_contrasts_{tag}.csv", index=False, float_format="%.4f")
    summarise(tag)


def summarise(tag, extra=None):
    res = pd.read_csv(qc.ROOT / "results" / f"qwen_deletion_test_{tag}.csv")
    rows = []
    for dim, g in res.groupby("dimension", sort=False):
        for kind, sign in [("positive", -1), ("negative", 1)]:
            top, rnd = g[f"delta_delete_{kind}"], g[f"delta_random_matched_to_{kind}"]
            rows.append({"analysis": "deletion test", "dimension": dim, "item": f"delete most {kind} 20% of lines", "n": len(g),
                         "mean_change": top.mean(), "mean_change_random_matched": rnd.mean(),
                         "share_in_expected_direction": float((np.sign(top) == sign).mean()),
                         "share_larger_than_random": float((sign * top > sign * rnd).mean()),
                         "wilcoxon_p_vs_random": float(wilcoxon(top, rnd).pvalue),
                         "r_linear_vs_recomputed": float(np.corrcoef(g[f"delta_linear_{kind}"], top)[0, 1]),
                         "label_sd_for_scale": float(g["label"].std())})
    out = pd.concat([pd.DataFrame(rows), extra], ignore_index=True) if extra is not None else pd.DataFrame(rows)
    out.to_csv(qc.ROOT / "results" / f"qwen_attribution_summary_{tag}.csv", index=False, float_format="%.4f")
    pd.set_option("display.width", 250, "display.max_columns", 30, "display.max_colwidth", 50)
    print(out.round(4).fillna("").to_string(index=False))


# ---------- lexicon stage ----------
def lexicon_stage(tag):
    import lexicon_baselines as lb
    df = qc.load_merge().set_index("Song")
    ls = pd.read_csv(qc.EMB_DIR / tag / "line_scores.csv")
    ls = ls[ls.dimension == "valence"].copy()
    text = [df.at[s, "lines"][j] for s, j in zip(ls.Song, ls.line)]
    ls["vader"] = [lb.vader.polarity_scores(t)["compound"] for t in text]
    ls["afinn"] = [lb.score_afinn(lb.TOKEN.findall(t.lower()))["afinn_matched_mean"] for t in text]
    rho = {m: ls.groupby("Song").apply(lambda g: spearmanr(g.line_score, g[m]).statistic if g[m].nunique() > 1 else np.nan) for m in ("vader", "afinn")}
    silent = ls.vader == 0
    extra = [{"analysis": "line-level agreement with lexicons", "dimension": "valence", "item": f"within-song Spearman, Qwen line score vs {m.upper()}",
              "n": int(rho[m].notna().sum()), "mean_change": float(rho[m].mean())} for m in rho]
    extra.append({"analysis": "line-level agreement with lexicons", "dimension": "valence", "item": "share of lines where VADER is exactly 0",
                  "n": len(ls), "mean_change": float(silent.mean())})
    extra.append({"analysis": "line-level agreement with lexicons", "dimension": "valence",
                  "item": "SD of Qwen line score on VADER-silent lines / on all lines", "n": int(silent.sum()),
                  "mean_change": float(ls.line_score[silent].std() / ls.line_score.std())})

    path = qc.ROOT / "results" / f"qwen_contrasts_{tag}.csv"
    pairs = pd.read_csv(path)
    for side in ("a", "b"):
        sc = pd.DataFrame([lb.score_text(t) for t in pairs[f"text_{side}"]])
        pairs[f"afinn_{side}"], pairs[f"vader_{side}"], pairs[f"nrc_valence_{side}"] = sc.afinn_matched_mean, sc.vader_line_mean, sc.nrc_valence
    pairs.to_csv(path, index=False, float_format="%.4f")
    sign = np.where(pairs.expected == "a > b", 1, -1)
    for kind, g in pairs.groupby("type", sort=False):
        sg = sign[g.index]
        for name, col in [("Qwen probe", "qwen_valence"), ("AFINN", "afinn"), ("VADER", "vader"), ("NRC-VAD", "nrc_valence")]:
            diff = (g[f"{col}_a"] - g[f"{col}_b"]) * sg
            extra.append({"analysis": "contrast pairs (invented text)", "dimension": "valence", "item": f"{kind}: {name}", "n": len(g),
                          "share_in_expected_direction": float((diff > 0).mean()), "mean_change": float(diff.mean())})
    summarise(tag, pd.DataFrame(extra))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--model", choices=list(qc.MODELS), default="qwen25-0.5b")
    ap.add_argument("--lexicon", action="store_true", help="CPU stage: add lexicon comparisons (needs afinn, vaderSentiment)")
    a = ap.parse_args()
    lexicon_stage(a.model) if a.lexicon else gpu_stage(a.model)
