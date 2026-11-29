"""Score MERGE lyrics with AFINN, VADER and NRC-VAD, then compare with MERGE labels.

Usage:  python src/lexicon_baselines.py [Complete|Balanced]

Outputs (in results/):
  merge_<variant>_lexicon_scores.csv   one row per song, all scores + MERGE labels
  merge_<variant>_lexicon_eval.csv     correlations and classification accuracy
"""
import re
import sys
from pathlib import Path

import pandas as pd
from afinn import Afinn
from scipy.stats import pearsonr, spearmanr
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

ROOT = Path(__file__).resolve().parent.parent
NRC = ROOT / "data/lexicons/nrc_vad/NRC-VAD-Lexicon-v2.1/NRC-VAD-Lexicon-v2.1.txt"
OUT = ROOT / "results"

TOKEN = re.compile(r"[a-z]+(?:'[a-z]+)?")
TAG = re.compile(r"\[[^\]]*\]")  # section markers such as [Chorus]
MAX_NGRAM = 4


def clean_lines(text):
    lines = (TAG.sub(" ", ln).strip() for ln in text.splitlines())
    return [ln for ln in lines if ln]


# ---------- AFINN (valence only) ----------
afinn = Afinn()


def score_afinn(tokens):
    vals = [afinn._dict[t] for t in tokens if t in afinn._dict]
    total = float(sum(vals))
    return {
        "afinn_sum": total,
        "afinn_per_word": total / len(tokens) if tokens else 0.0,
        "afinn_matched_mean": total / len(vals) if vals else 0.0,
        "afinn_coverage": len(vals) / len(tokens) if tokens else 0.0,
    }


# ---------- VADER (valence only) ----------
vader = SentimentIntensityAnalyzer()


def score_vader(lines):
    # The document-level compound saturates at +/-1 on long texts, so the
    # mean of per-line compounds is reported as the main VADER score.
    per_line = [vader.polarity_scores(ln)["compound"] for ln in lines]
    return {
        "vader_line_mean": sum(per_line) / len(per_line) if per_line else 0.0,
        "vader_doc_compound": vader.polarity_scores("\n".join(lines))["compound"],
    }


# ---------- NRC-VAD v2.1 (valence, arousal, dominance; scores in -1..1) ----------
def load_nrc():
    df = pd.read_csv(NRC, sep="\t", keep_default_na=False)
    return {
        str(t).lower(): (v, a, d)
        for t, v, a, d in df[["term", "valence", "arousal", "dominance"]].itertuples(index=False)
    }


nrc = load_nrc()


def score_nrc(tokens):
    """Mean V/A/D over matched terms, greedy longest match so phrases win over words."""
    hits, covered, i = [], 0, 0
    while i < len(tokens):
        for n in range(min(MAX_NGRAM, len(tokens) - i), 0, -1):
            term = " ".join(tokens[i : i + n])
            if term in nrc:
                hits.append(nrc[term])
                covered += n
                i += n
                break
        else:
            i += 1
    if not hits:
        return {"nrc_valence": 0.0, "nrc_arousal": 0.0, "nrc_dominance": 0.0, "nrc_coverage": 0.0}
    k = len(hits)
    return {
        "nrc_valence": sum(h[0] for h in hits) / k,
        "nrc_arousal": sum(h[1] for h in hits) / k,
        "nrc_dominance": sum(h[2] for h in hits) / k,
        "nrc_coverage": covered / len(tokens),
    }


def score_text(text):
    """All lexicon scores for one lyric text (used by the other scripts)."""
    lines = clean_lines(text)
    tokens = TOKEN.findall(" ".join(lines).lower())
    return {"n_words": len(tokens), **score_afinn(tokens), **score_vader(lines), **score_nrc(tokens)}


# ---------- run ----------
def main():
    VARIANT = sys.argv[1] if len(sys.argv) > 1 else "Complete"
    MERGE = ROOT / "data" / "merge" / f"MERGE_Lyrics_{VARIANT}"
    low = VARIANT.lower()
    av = pd.read_csv(MERGE / f"merge_lyrics_{low}_av_values.csv")
    meta = pd.read_csv(MERGE / f"merge_lyrics_{low}_metadata.csv", encoding="utf8", encoding_errors="replace")
    df = av.merge(meta[["Song", "Quadrant", "Artist", "Title", "Genres"]], on="Song", validate="1:1")
    df = df.rename(columns={"Arousal": "merge_arousal", "Valence": "merge_valence"})

    rows = []
    for song, quad in zip(df["Song"], df["Quadrant"]):
        text = (MERGE / quad / f"{song}.txt").read_text(encoding="utf8", errors="replace")
        rows.append({"Song": song, **score_text(text)})
    df = df.merge(pd.DataFrame(rows), on="Song")

    OUT.mkdir(exist_ok=True)
    df.to_csv(OUT / f"merge_{low}_lexicon_scores.csv", index=False)

    # Correlation with MERGE continuous labels
    pairs = [
        ("AFINN (per word)", "afinn_per_word", "merge_valence"),
        ("AFINN (matched mean)", "afinn_matched_mean", "merge_valence"),
        ("AFINN (sum)", "afinn_sum", "merge_valence"),
        ("VADER (line mean)", "vader_line_mean", "merge_valence"),
        ("VADER (doc compound)", "vader_doc_compound", "merge_valence"),
        ("NRC-VAD valence", "nrc_valence", "merge_valence"),
        ("NRC-VAD arousal", "nrc_arousal", "merge_arousal"),
        ("NRC-VAD dominance", "nrc_dominance", "merge_valence"),
        ("NRC-VAD dominance", "nrc_dominance", "merge_arousal"),
    ]
    ev = []
    for name, col, target in pairs:
        r, _ = pearsonr(df[col], df[target])
        rho, p = spearmanr(df[col], df[target])
        row = {"score": name, "target": target, "pearson_r": r, "spearman_rho": rho, "spearman_p": p}
        # Binary accuracy: is the song in the positive half (valence: Q1/Q4, arousal: Q1/Q2)?
        truth = df["Quadrant"].isin(["Q1", "Q4"] if target == "merge_valence" else ["Q1", "Q2"])
        row["acc_zero_cut"] = ((df[col] > 0) == truth).mean()
        row["acc_median_cut"] = ((df[col] > df[col].median()) == truth).mean()
        row["majority_baseline"] = max(truth.mean(), 1 - truth.mean())
        ev.append(row)
    ev = pd.DataFrame(ev)
    ev.to_csv(OUT / f"merge_{low}_lexicon_eval.csv", index=False)

    # Four-quadrant accuracy, only possible for NRC-VAD (the only tool with arousal)
    def quadrant(v_pos, a_pos):
        return v_pos.map({True: "R", False: "L"}).str.cat(a_pos.map({True: "U", False: "D"})).map(
            {"RU": "Q1", "LU": "Q2", "LD": "Q3", "RD": "Q4"}
        )

    q_zero = quadrant(df["nrc_valence"] > 0, df["nrc_arousal"] > 0)
    q_med = quadrant(df["nrc_valence"] > df["nrc_valence"].median(), df["nrc_arousal"] > df["nrc_arousal"].median())

    pd.set_option("display.width", 200, "display.float_format", "{:.3f}".format)
    print(f"MERGE Lyrics {VARIANT}: {len(df)} songs, median {int(df['n_words'].median())} words")
    print(f"Word coverage  AFINN {df['afinn_coverage'].mean():.1%}   NRC-VAD {df['nrc_coverage'].mean():.1%}")
    print(f"VADER doc compound at |x|>0.95: {(df['vader_doc_compound'].abs() > 0.95).mean():.1%} of songs\n")
    print(ev.drop(columns="spearman_p").to_string(index=False))
    print(f"\nNRC-VAD 4-quadrant accuracy: zero cut {(q_zero == df['Quadrant']).mean():.3f}, "
          f"median cut {(q_med == df['Quadrant']).mean():.3f}, chance ~0.25")
    print("\nMean score by MERGE quadrant")
    print(df.groupby("Quadrant")[["merge_valence", "merge_arousal", "afinn_per_word", "vader_line_mean",
                                  "nrc_valence", "nrc_arousal", "nrc_dominance"]].mean().to_string())


if __name__ == "__main__":
    main()
