"""
Aggregate the per-model stylometric SHAP importances.

Reads xai_hand_shap_by_model.csv (rows = model, cols = stylometric feature,
values = mean|SHAP|) produced by xai_pipeline.py, and writes:

  xai_feature_ranking.png   horizontal bar: mean relative importance across
                            all models, with across-model spread (std)
  xai_feature_heatmap.png   model x feature heatmap of relative importance
  xai_feature_ranking.csv   the ranked table behind the bar chart

Importances are normalised within each model (each model's stylometric SHAP
sums to 1) so models with different margins/test sizes are comparable — the
figure answers "which features give synthetic notes away, across models",
not "which model has larger SHAP magnitudes".

Usage:
  python aggregate_xai.py                 # reads ./xai_hand_shap_by_model.csv
  RESULTS_DIR=/path python aggregate_xai.py
"""
import matplotlib
matplotlib.use("Agg")

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

RESULTS = os.environ.get("RESULTS_DIR", os.getcwd())
SRC = os.path.join(RESULTS, "xai_hand_shap_by_model.csv")

# optional preferred model order (families small->large); any missing are appended
ORDER = [
    "freegen_phi", "freegen_phi-4", "freegen_gemma", "freegen_gptoss",
    "freegen_llama", "freegen_mistral",
    "rewrite_phi", "rewrite_phi-4", "rewrite_gemma", "rewrite_gptoss",
    "rewrite_llama", "rewrite_mistral", "augmented",
]


def main():
    df = pd.read_csv(SRC, index_col=0).fillna(0.0)          # rows=model, cols=feature

    # normalise each model's stylometric importances to a share (sums to 1)
    rel = df.div(df.sum(axis=1).replace(0, np.nan), axis=0).fillna(0.0)
    rel = rel[~rel.index.str.contains("refined")]      # baseline (original) condition only
    rel = rel.drop(index="augmented", errors="ignore")  # drop the pooled-model row

    # order models, keep only ones present
    models = [m for m in ORDER if m in rel.index] + [m for m in rel.index if m not in ORDER]
    rel = rel.loc[models]

    # rank features by mean relative importance across models
    mean_imp = rel.mean(axis=0).sort_values(ascending=False)
    std_imp = rel.std(axis=0).reindex(mean_imp.index)
    rel = rel[mean_imp.index]                                # column order = ranking

    ranking = pd.DataFrame({"feature": mean_imp.index,
                            "mean_rel_importance": mean_imp.values,
                            "std_across_models": std_imp.values})
    ranking.to_csv(os.path.join(RESULTS, "xai_feature_ranking.csv"), index=False)

    # ---- Figure 1: ranked bar with across-model spread ----
    fig, ax = plt.subplots(figsize=(9, 6))
    y = np.arange(len(mean_imp))[::-1]
    lower = np.minimum(std_imp.values, mean_imp.values)   # mean|SHAP| >= 0, so no negative whisker
    ax.barh(y, mean_imp.values, xerr=[lower, std_imp.values], color="#4C72B0",
            ecolor="0.4", capsize=3, height=0.7)
    ax.set_yticks(y)
    ax.set_yticklabels(mean_imp.index)
    ax.set_xlabel("Mean relative SHAP importance across models (± std)")
    ax.set_title("What gives synthetic notes away, across frontier models")
    ax.margins(y=0.01)
    fig.tight_layout()
    fig.savefig(os.path.join(RESULTS, "xai_feature_ranking.png"), dpi=150, bbox_inches="tight")
    plt.close(fig)

    # ---- Figure 2: model x feature heatmap ----
    fig, ax = plt.subplots(figsize=(1.1 * len(rel.columns) + 3, 0.5 * len(rel.index) + 2))
    im = ax.imshow(rel.values, aspect="auto", cmap="magma")
    ax.set_xticks(range(len(rel.columns)))
    ax.set_xticklabels(rel.columns, rotation=45, ha="right")
    ax.set_yticks(range(len(rel.index)))
    ax.set_yticklabels(rel.index)
    ax.set_title("Relative stylometric SHAP importance (per model)")
    for i in range(rel.shape[0]):
        for j in range(rel.shape[1]):
            v = rel.values[i, j]
            ax.text(j, i, f"{v:.2f}", ha="center", va="center",
                    color="white" if v < rel.values.max() * 0.6 else "black", fontsize=7)
    fig.colorbar(im, ax=ax, label="relative importance (row-normalised)")
    fig.tight_layout()
    fig.savefig(os.path.join(RESULTS, "xai_feature_heatmap.png"), dpi=150, bbox_inches="tight")
    plt.close(fig)

    print("Top features across all models:")
    for f, v in mean_imp.head(5).items():
        print(f"  {f:22s} {v:.3f}")
    print(f"\nWrote xai_feature_ranking.png, xai_feature_heatmap.png, xai_feature_ranking.csv -> {RESULTS}/")


if __name__ == "__main__":
    main()