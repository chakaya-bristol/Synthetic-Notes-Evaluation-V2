"""
Three-way aggregation (original / refined / refined2) over the full feature space,
read from xai_shap_top_features.csv. Buckets features into stylometric /
function_word / other_token to show where the detector's signal lives per condition.
Usage:  RESULTS_DIR=/path python aggregate_xai_refined.py
"""
import matplotlib
matplotlib.use("Agg")
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

RESULTS = os.environ.get("RESULTS_DIR", os.getcwd())
SRC = os.path.join(RESULTS, "xai_shap_top_features.csv")

HAND = {"word_count","sentence_count","avg_sentence_length","sentence_length_std",
        "sentence_length_cv","vocab_richness","uppercase_word_ratio","comma_density",
        "colon_density","semicolon_density","paren_density","flesch","connector_density"}
FUNCTION_WORDS = {
    "the","a","an","and","or","but","is","was","were","are","be","been","being",
    "of","to","in","on","for","with","at","by","from","as","that","this","these",
    "those","it","its","he","she","they","we","you","your","his","her","their",
    "has","have","had","do","does","did","will","would","can","could","not","no",
    "which","who","there","then","than","so","if","into","out","up","down","about",
    "over","under","after","before","per","also","both","each","any","all","upon",
}

def bucket(feature):
    if feature in HAND:
        return "stylometric"
    toks = str(feature).split()
    if toks and all(t in FUNCTION_WORDS for t in toks):
        return "function_word"
    return "other_token"

def group_of(m):
    if "refined2" in m: return "refined2"
    if "refined"  in m: return "refined"
    return "original"

def aggregate(sub):
    tot = sub.groupby("model")["mean_abs_shap"].transform("sum")
    sub = sub.assign(share=sub["mean_abs_shap"] / tot)
    pivot = sub.pivot_table(index="model", columns="feature", values="share", fill_value=0.0)
    mean_imp = pivot.mean(axis=0).sort_values(ascending=False)
    ranking = pd.DataFrame({"feature": mean_imp.index,
                            "mean_rel_importance": mean_imp.values,
                            "std_across_models": pivot.std(axis=0).reindex(mean_imp.index).values})
    ranking["type"] = ranking["feature"].map(bucket)
    sub2 = sub.assign(type=sub["feature"].map(bucket))
    buckets = sub2.groupby(["model","type"])["share"].sum().groupby("type").mean()
    return ranking, buckets

def main():
    df = pd.read_csv(SRC)
    df = df[df["model"] != "augmented"]
    df["grp"] = df["model"].map(group_of)
    out = {}
    for name in ["original", "refined", "refined2"]:
        g = df[df.grp == name]
        if g.empty:
            continue
        ranking, buckets = aggregate(g)
        ranking.to_csv(os.path.join(RESULTS, f"xai_feature_ranking_{name}.csv"), index=False)
        out[name] = ranking
        n = g["model"].nunique()
        print(f"\n=== {name}  ({n} models) ===")
        print("  signal by bucket (mean share of top-20):")
        for t in ["stylometric","function_word","other_token"]:
            print(f"    {t:15s} {buckets.get(t, 0.0):.3f}")
        print("  top 12 features:")
        for _, r in ranking.head(12).iterrows():
            print(f"    {r['feature']:24s} {r['mean_rel_importance']:.3f}  [{r['type']}]")

    cmap = {"stylometric": "#4C72B0", "function_word": "#C44E52", "other_token": "#8C8C8C"}
    titles = {"original": "Original (no refinement)",
              "refined": "Aggressive refinement",
              "refined2": "Calibrated refinement"}
    for name, ranking in out.items():
        top = ranking.head(15)[::-1]
        fig, ax = plt.subplots(figsize=(9, 6))
        ax.barh(range(len(top)), top["mean_rel_importance"], color=[cmap[t] for t in top["type"]])
        ax.set_yticks(range(len(top))); ax.set_yticklabels(top["feature"])
        ax.set_xlabel("Mean relative SHAP importance across models")
        ax.set_title(f"Where the detector's signal lives — {titles.get(name, name)}")
        ax.legend(handles=[Patch(color=c, label=l) for l, c in cmap.items()], frameon=False)
        fig.tight_layout()
        fig.savefig(os.path.join(RESULTS, f"xai_feature_ranking_{name}.png"), dpi=150, bbox_inches="tight")
        plt.close(fig)

if __name__ == "__main__":
    main()
