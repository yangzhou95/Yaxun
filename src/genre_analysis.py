"""Genre analysis on MERGE.

Part 1 (confound check): does the LLM's lead over the lexicons hold *inside* a genre,
or was it driven by recognising genre vocabulary?
Part 2 (research question 1): how do "heavy" and "soothing" genres differ in lyric
valence, arousal and dominance?

Usage:  python src/genre_analysis.py
Needs results/merge_complete_all_scores.csv (from compare_llm_lexicons.py).
Outputs: results/genre_within_eval.csv, results/genre_profiles.csv, results/heavy_vs_soothing.csv
"""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu, pearsonr

ROOT = Path(__file__).resolve().parent.parent
TOOLS = [("AFINN", "afinn_matched_mean", "merge_valence"), ("VADER", "vader_line_mean", "merge_valence"),
         ("NRC-VAD", "nrc_valence", "merge_valence"), ("LLM", "llm_valence", "merge_valence"),
         ("NRC-VAD", "nrc_arousal", "merge_arousal"), ("LLM", "llm_arousal", "merge_arousal")]
MIN_N = 60

# Groups fixed before looking at the scores. A song belongs to a group if any AllMusic
# genre or style tag contains one of the keywords; songs matching both groups are dropped.
HEAVY = ["metal", "hardcore", "hard rock", "gangsta", "thrash", "grindcore", "industrial", "punk"]
SOOTHING = ["soft rock", "adult contemporary", "easy listening", "new age", "vocal jazz", "traditional pop",
            "standards", "singer/songwriter", "folk", "smooth", "ambient", "quiet storm", "lullab"]
HEAVY_SUB = {"Metal / hard rock": ["metal", "hard rock", "thrash", "grindcore", "industrial"],
             "Punk / hardcore punk": ["punk"], "Hardcore / gangsta rap": ["hardcore rap", "gangsta"]}


def has(tags, keys):
    return any(k in t for t in tags for k in keys)


def cohens_d(a, b):
    s = np.sqrt(((len(a) - 1) * a.var(ddof=1) + (len(b) - 1) * b.var(ddof=1)) / (len(a) + len(b) - 2))
    return (a.mean() - b.mean()) / s


def main():
    pd.set_option("display.width", 220, "display.float_format", "{:.3f}".format)
    df = pd.read_csv(ROOT / "results" / "merge_complete_all_scores.csv")
    meta = pd.read_csv(ROOT / "data/merge/MERGE_Lyrics_Complete/merge_lyrics_complete_metadata.csv", encoding_errors="replace")
    df = df.merge(meta[["Song", "Styles"]], on="Song")
    split = lambda s: [t.strip() for t in str(s).split(",") if t.strip() and t.strip() != "nan"]
    df["genres"] = df["Genres"].map(split)
    df["tags"] = (df["Genres"].fillna("") + "," + df["Styles"].fillna("")).map(lambda s: [t.lower() for t in split(s)])
    df["genre1"] = df["genres"].map(lambda g: g[0] if g else None)  # first-listed genre, used as the song's main genre

    # ---------------- Part 1: confound check ----------------
    print("=" * 30, "PART 1: within-genre validity", "=" * 30)
    g = df.dropna(subset=["genre1"]).copy()
    big = g["genre1"].value_counts()
    big = big[big >= MIN_N]
    print(f"{len(g)} songs have a genre; {len(big)} main genres have {MIN_N}+ songs, covering {big.sum()} songs\n")

    rows = []
    for name, col, target in TOOLS:
        r_all = pearsonr(df[col], df[target])[0]
        # pooled within-genre: remove each genre's mean from score and label, then correlate
        gg = g[g["genre1"].isin(big.index)]
        xs = gg[col] - gg.groupby("genre1")[col].transform("mean")
        ys = gg[target] - gg.groupby("genre1")[target].transform("mean")
        per = {k: pearsonr(v[col], v[target])[0] for k, v in gg.groupby("genre1")}
        rows.append({"tool": name, "target": target.replace("merge_", ""), "r_all_songs": r_all,
                     "r_within_genre_pooled": pearsonr(xs, ys)[0], "r_min_genre": min(per.values()),
                     "r_median_genre": float(np.median(list(per.values()))), **{f"r[{k}]": per[k] for k in big.index}})
    within = pd.DataFrame(rows)
    within.to_csv(ROOT / "results" / "genre_within_eval.csv", index=False)
    print(within[["tool", "target", "r_all_songs", "r_within_genre_pooled", "r_median_genre", "r_min_genre"]].to_string(index=False))
    print("\nPearson r inside each main genre (n in header):")
    per_tab = within.set_index(["tool", "target"])[[f"r[{k}]" for k in big.index]]
    per_tab.columns = [f"{k} ({big[k]})" for k in big.index]
    print(per_tab.T.to_string())

    lead_v = [within.loc[3, f"r[{k}]"] - max(within.loc[i, f"r[{k}]"] for i in (0, 1, 2)) for k in big.index]
    lead_a = [within.loc[5, f"r[{k}]"] - within.loc[4, f"r[{k}]"] for k in big.index]
    print(f"\nLLM beats the best lexicon on valence in {sum(x > 0 for x in lead_v)}/{len(big)} genres "
          f"(smallest lead {min(lead_v):+.2f}); on arousal in {sum(x > 0 for x in lead_a)}/{len(big)} (smallest lead {min(lead_a):+.2f})")

    # How much of the labels is explained by genre alone? (eta squared of main genre)
    for t in ("merge_valence", "merge_arousal"):
        gg = g[g["genre1"].isin(big.index)]
        eta = ((gg.groupby("genre1")[t].transform("mean") - gg[t].mean()) ** 2).sum() / ((gg[t] - gg[t].mean()) ** 2).sum()
        print(f"Share of {t.replace('merge_', '')} variance explained by main genre alone: {eta:.1%}")

    # Quadrant accuracy inside Pop/Rock, using cut points fitted on Pop/Rock only
    pr = g[g["genre1"] == "Pop/Rock"]
    quad = lambda v, a: np.select([v & a, ~v & a, ~v & ~a], ["Q1", "Q2", "Q3"], "Q4")
    for nm, v, a in [("NRC-VAD", "nrc_valence", "nrc_arousal"), ("LLM", "llm_valence", "llm_arousal")]:
        acc_all = (quad(df[v] > df[v].median(), df[a] > df[a].median()) == df["Quadrant"]).mean()
        acc_pr = (quad(pr[v] > pr[v].median(), pr[a] > pr[a].median()) == pr["Quadrant"]).mean()
        print(f"Four-quadrant accuracy (median cuts) {nm}: all songs {acc_all:.3f}, Pop/Rock only {acc_pr:.3f} (n={len(pr)})")

    # ---------------- Part 2: genre emotion profiles ----------------
    print("\n" + "=" * 30, "PART 2: lyric emotion by genre (LLM ratings, 1-9)", "=" * 30)
    dims = ["llm_valence", "llm_arousal", "llm_dominance"]
    prof = g[g["genre1"].isin(big.index)].groupby("genre1")[dims + ["merge_valence", "merge_arousal"]].agg(["mean"]).droplevel(1, axis=1)
    prof.insert(0, "n", big)
    prof = prof.sort_values("llm_arousal", ascending=False)
    prof.to_csv(ROOT / "results" / "genre_profiles.csv")
    print(prof.to_string())

    df["heavy"], df["soothing"] = df["tags"].map(lambda t: has(t, HEAVY)), df["tags"].map(lambda t: has(t, SOOTHING))
    both = (df["heavy"] & df["soothing"]).sum()
    H, S = df[df["heavy"] & ~df["soothing"]], df[df["soothing"] & ~df["heavy"]]
    print(f"\nHeavy: {len(H)} songs, soothing: {len(S)} songs ({both} matching both were dropped)")
    print("Quadrant shares:")
    print(pd.DataFrame({"heavy": H["Quadrant"].value_counts(normalize=True), "soothing": S["Quadrant"].value_counts(normalize=True)}).sort_index().to_string())

    rows = []
    for label, col in [("LLM valence", "llm_valence"), ("LLM arousal", "llm_arousal"), ("LLM dominance", "llm_dominance"),
                       ("NRC-VAD valence", "nrc_valence"), ("NRC-VAD arousal", "nrc_arousal"), ("NRC-VAD dominance", "nrc_dominance"),
                       ("AFINN valence", "afinn_matched_mean"), ("VADER valence", "vader_line_mean"),
                       ("MERGE label valence", "merge_valence"), ("MERGE label arousal", "merge_arousal")]:
        rows.append({"measure": label, "heavy_mean": H[col].mean(), "soothing_mean": S[col].mean(),
                     "cohens_d": cohens_d(H[col], S[col]), "p_mannwhitney": mannwhitneyu(H[col], S[col]).pvalue})
    hs = pd.DataFrame(rows)
    hs.to_csv(ROOT / "results" / "heavy_vs_soothing.csv", index=False)
    print("\nHeavy vs soothing (Cohen's d > 0 means heavy is higher):")
    print(hs.to_string(index=False, formatters={"p_mannwhitney": "{:.1e}".format}))

    print("\nSub-groups of heavy music (LLM ratings):")
    sub = {k: df[df["tags"].map(lambda t: has(t, v)) & ~df["soothing"]] for k, v in HEAVY_SUB.items()}
    sub["Soothing (all)"] = S
    print(pd.DataFrame({k: {"n": len(v), **v[dims].mean().to_dict(), "share negative valence (<5)": (v.llm_valence < 5).mean(),
                            "share high dominance (>5)": (v.llm_dominance > 5).mean()} for k, v in sub.items()}).T.to_string())

    # Among negative lyrics only: is negativity in heavy music more empowered than in soothing music?
    Hn, Sn = H[H.llm_valence < 5], S[S.llm_valence < 5]
    print(f"\nNegative lyrics only (LLM valence < 5): heavy n={len(Hn)}, soothing n={len(Sn)}")
    for c in ("llm_arousal", "llm_dominance"):
        print(f"  {c}: heavy {Hn[c].mean():.2f} vs soothing {Sn[c].mean():.2f}  (d = {cohens_d(Hn[c], Sn[c]):+.2f}, p = {mannwhitneyu(Hn[c], Sn[c]).pvalue:.1e})")


if __name__ == "__main__":
    main()
