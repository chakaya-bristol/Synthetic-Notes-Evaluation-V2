"""
Batched XAI pipeline for the synthetic-note detectors.

Loops over every xgb_bundle_*.joblib and produces, per model:
  Q1  global SHAP beeswarm + mean|SHAP| ranking + permutation importance
  Q2  PDP/ICE for the stylometric features (+ flip % and threshold)
  Q3  local SHAP waterfalls (one caught-synthetic, one correct-real note)

and three cross-model summary CSVs:
  xai_shap_top_features.csv   top-20 features by mean|SHAP|, per model
  xai_hand_shap_by_model.csv  mean|SHAP| of every stylometric feature, model x feature
  xai_pdp_thresholds.csv      PDP flip % and threshold per feature, per model

Efficiency vs the per-notebook version: SHAP values and the hand-feature model
are each computed ONCE per bundle and shared across Q1/Q2/Q3.

Usage:
  python xai_pipeline.py                      # all bundles in RESULTS_DIR
  python xai_pipeline.py rewrite_mistral ...  # only the named tags
  RESULTS_DIR=/path python xai_pipeline.py     # bundles live elsewhere
"""
import matplotlib
matplotlib.use("Agg")                       # headless: just save PNGs

import os, glob, sys, joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import shap
from sklearn.inspection import permutation_importance
from xgboost import XGBClassifier

RESULTS = os.environ.get("RESULTS_DIR", os.getcwd())
FIGDIR  = os.path.join(RESULTS, "xai_figs")
os.makedirs(FIGDIR, exist_ok=True)

# stylometric features to sweep in Q2 (skipped automatically if absent)
PDP_FEATURES = ["avg_sentence_length", "vocab_richness", "connector_density",
                "flesch", "sentence_length_cv", "word_count"]
COL = {0: "#4C72B0", 1: "#C44E52"}          # real, synthetic
LBL = {0: "real", 1: "synthetic"}


def hand_model(htr, tr_y):
    """XGBoost on the hand-crafted features only (interpretable inputs for PFI/PDP)."""
    return XGBClassifier(
        n_estimators=300, max_depth=3, learning_rate=0.05,
        subsample=0.8, colsample_bytree=0.5, reg_alpha=1.0, reg_lambda=2.0,
        eval_metric="logloss", random_state=42,
    ).fit(htr.values, np.asarray(tr_y).astype(int))


def q1_global(tag, b, shap_values, clf_hand):
    feat_names, hand_names = b["feat_names"], b["hand_names"]
    Xte, hte, te_y = b["Xte"], b["hte"], np.array(b["te_y"])

    mean_abs = np.abs(shap_values).mean(axis=0)
    order = np.argsort(mean_abs)[::-1]
    top = [(feat_names[i], float(mean_abs[i])) for i in order[:20]]

    # permutation importance on the interpretable block only
    pfi = permutation_importance(clf_hand, hte.values, te_y, scoring="roc_auc",
                                 n_repeats=10, random_state=42)
    pfi_rows = [(hand_names[i], float(pfi.importances_mean[i]), float(pfi.importances_std[i]))
                for i in np.argsort(pfi.importances_mean)[::-1]]

    # beeswarm
    Xte_dense = Xte.toarray() if hasattr(Xte, "toarray") else Xte
    shap.summary_plot(shap_values, Xte_dense, feature_names=feat_names,
                      max_display=20, show=False)
    plt.title(f"SHAP summary — {tag}")
    plt.tight_layout()
    plt.savefig(f"{FIGDIR}/q1_shap_{tag}.png", dpi=150, bbox_inches="tight")
    plt.close()

    # mean|SHAP| restricted to the stylometric features (for the cross-model table)
    idx = {n: i for i, n in enumerate(feat_names)}
    hand_shap = {h: float(mean_abs[idx[h]]) for h in hand_names if h in idx}
    return top, pfi_rows, hand_shap


def ice_curves(model, Xs, j, n_grid=50, q=(0.01, 0.99)):
    lo, hi = np.quantile(Xs[:, j], q)
    if lo == hi:
        lo, hi = Xs[:, j].min(), Xs[:, j].max()
    grid = np.linspace(lo, hi, n_grid)
    score = np.empty((len(Xs), n_grid))
    prob = np.empty((len(Xs), n_grid))
    for k, v in enumerate(grid):
        Xm = Xs.copy(); Xm[:, j] = v
        score[:, k] = model.predict(Xm, output_margin=True)
        prob[:, k] = model.predict_proba(Xm)[:, 1]
    return grid, score, prob


def q2_effects(tag, b, clf_hand):
    hand_names = b["hand_names"]
    htr, tr_y = b["htr"], np.asarray(b["tr_y"]).astype(int)
    feats = [f for f in PDP_FEATURES if f in hand_names]

    X = htr.values
    rng = np.random.default_rng(42)
    sub = rng.choice(len(X), size=min(300, len(X)), replace=False)
    Xs, ys = X[sub], tr_y[sub]

    fig, axes = plt.subplots(2, 3, figsize=(16, 9), sharey=True)
    axes = axes.ravel()
    rows = []
    for ax, f in zip(axes, feats):
        j = hand_names.index(f)
        grid, score, prob = ice_curves(clf_hand, Xs, j)
        score = score - score[:, [0]]
        for c in (0, 1):
            m = ys == c
            if not m.any():
                continue
            ax.plot(grid, score[m].T, color=COL[c], alpha=0.15, lw=0.8)
            ax.plot(grid, score[m].mean(0), color=COL[c], lw=2.5)
        ax.plot(grid, score.mean(0), color="k", ls="--", lw=1.8)
        ax.set_xlim(grid.min(), grid.max())
        ax.axhline(0, color="0.7", lw=0.6, zorder=0)
        trans = ax.get_xaxis_transform()
        for c in (0, 1):
            v = Xs[ys == c, j]
            v = v[(v >= grid.min()) & (v <= grid.max())]
            ax.plot(v, np.full(len(v), 0.01), "|", color=COL[c], ms=6,
                    alpha=0.5, transform=trans, clip_on=False)
        crosses = (prob.max(1) > 0.5) & (prob.min(1) < 0.5)
        pct = 100 * crosses.mean()
        if crosses.any():
            k = [np.argmax(np.abs(np.diff((r > 0.5).astype(int)))) for r in prob[crosses]]
            thr = float(np.median(grid[k]))
            ax.axvline(thr, color="0.4", ls=":", lw=1.2)
            ax.set_title(f"{f}   flips {pct:.0f}%  (~{thr:.3g})", fontsize=10)
            rows.append({"model": tag, "feature": f, "flip_pct": round(pct, 1), "threshold": f"{thr:.3g}"})
        else:
            ax.set_title(f"{f}   flips {pct:.0f}%", fontsize=10)
            rows.append({"model": tag, "feature": f, "flip_pct": round(pct, 1), "threshold": "—"})
        ax.set_xlabel(f)
        ax.set_ylabel("Δ model score (higher = more synthetic)")
    for ax in axes[len(feats):]:
        ax.set_visible(False)
    handles = [Line2D([], [], color=COL[c], lw=2.5, label=f"{LBL[c]} (mean)") for c in (0, 1)]
    handles += [Line2D([], [], color="k", ls="--", lw=1.8, label="overall"),
                Line2D([], [], color="0.4", ls=":", lw=1.2, label="flip point")]
    fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False,
               bbox_to_anchor=(0.5, -0.02))
    fig.suptitle(f"PDP/ICE — {tag}   (model score, centred; ICE coloured by true class)")
    fig.tight_layout()
    fig.savefig(f"{FIGDIR}/q2_pdp_{tag}.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    return rows


def q3_local(tag, b, shap_values, explainer):
    feat_names = b["feat_names"]
    te_x, te_y = b["te_x"], np.array(b["te_y"])
    prob, pred = np.array(b["prob"]), np.array(b["pred"])
    base = explainer.expected_value

    syn = np.where((te_y == 1) & (pred == 1))[0]
    real = np.where((te_y == 0) & (pred == 0))[0]
    if len(syn) == 0 or len(real) == 0:
        return
    syn_i = int(syn[np.argmax(prob[syn])])
    real_i = int(real[np.argmin(prob[real])])
    for label, i in [("synthetic", syn_i), ("real", real_i)]:
        shap.plots._waterfall.waterfall_legacy(
            base, shap_values[i], feature_names=feat_names, max_display=15, show=False)
        plt.title(f"{tag} — {label} note (P_syn={prob[i]:.3f})")
        plt.tight_layout()
        plt.savefig(f"{FIGDIR}/q3_waterfall_{tag}_{label}.png", dpi=150, bbox_inches="tight")
        plt.close()


def run_one(path):
    tag = os.path.basename(path)[len("xgb_bundle_"):-len(".joblib")]
    print(f"\n=== {tag} ===", flush=True)
    b = joblib.load(path)

    explainer = shap.TreeExplainer(b["clf"])
    shap_values = explainer.shap_values(b["Xte"])      # computed once, shared Q1 + Q3
    clf_hand = hand_model(b["htr"], b["tr_y"])          # fitted once, shared Q1 PFI + Q2

    top, pfi_rows, hand_shap = q1_global(tag, b, shap_values, clf_hand)
    flip_rows = q2_effects(tag, b, clf_hand)
    q3_local(tag, b, shap_values, explainer)

    print(f"  top features: {', '.join(n for n, _ in top[:5])}", flush=True)
    return tag, top, hand_shap, flip_rows


def main():
    wanted = set(sys.argv[1:])
    bundles = sorted(glob.glob(f"{RESULTS}/xgb_bundle_*.joblib"))
    if wanted:
        bundles = [p for p in bundles
                   if os.path.basename(p)[len("xgb_bundle_"):-len(".joblib")] in wanted]
    if not bundles:
        sys.exit(f"No matching bundles in {RESULTS}")

    shap_top_rows, hand_shap_by_model, pdp_rows = [], {}, []
    for path in bundles:
        tag, top, hand_shap, flips = run_one(path)
        for rank, (f, v) in enumerate(top, 1):
            shap_top_rows.append({"model": tag, "rank": rank, "feature": f, "mean_abs_shap": v})
        hand_shap_by_model[tag] = hand_shap
        pdp_rows.extend(flips)

    pd.DataFrame(shap_top_rows).to_csv(f"{RESULTS}/xai_shap_top_features.csv", index=False)
    pd.DataFrame(hand_shap_by_model).T.to_csv(f"{RESULTS}/xai_hand_shap_by_model.csv")
    pd.DataFrame(pdp_rows).to_csv(f"{RESULTS}/xai_pdp_thresholds.csv", index=False)
    print(f"\nDone. Figures -> {FIGDIR}/ ; summary CSVs -> {RESULTS}/", flush=True)


if __name__ == "__main__":
    main()