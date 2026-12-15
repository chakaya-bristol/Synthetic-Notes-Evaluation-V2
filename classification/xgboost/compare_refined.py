import random
import numpy as np, pandas as pd
import xgboost_classify as X

MODELS = ["gemma", "phi-4", "gptoss", "llama", "mistral"]
KEY = ["word_count", "sentence_count", "avg_sentence_length",
       "vocab_richness", "flesch", "uppercase_word_ratio"]

def feat_means(texts):
    return pd.DataFrame([X.extract_features(t) for t in texts]).mean()

# REAL: the same 1000-note sample the classifier trained against
random.seed(X.SEED)
real_sample = random.sample(X.real_texts, X.N_REAL)
real_mean = feat_means(real_sample)
print(f"\nREAL: {len(real_sample)} notes sampled\n", flush=True)

rows = [{"mode": "-", "model": "(real)", "group": "real", "n": len(real_sample),
         **real_mean.to_dict()}]

for mode in X.MODES:
    for m in MODELS:
        for group, suffix in [("original", ""), ("refined", "_refined")]:
            path = f"{X.PROC}/synthetic_{mode}_{m}{suffix}.csv"
            try:
                df = pd.read_csv(path)
            except FileNotFoundError:
                print(f"  [skip] missing {path}", flush=True)
                continue
            texts = df["generated_text"].astype(str).tolist()
            rows.append({"mode": mode, "model": m, "group": group, "n": len(texts),
                         **feat_means(texts).to_dict()})

full = pd.DataFrame(rows)
full.to_csv(f"{X.OUT}/refined_feature_comparison.csv", index=False)
print(f"Saved per-model table -> {X.OUT}/refined_feature_comparison.csv", flush=True)

# How far did refinement move the synthetic mean toward real?
syn = full[full.group.isin(["original", "refined"])]
summ = []
for mode in X.MODES:
    for feat in KEY:
        rv = real_mean[feat]
        o  = syn[(syn.group == "original") & (syn["mode"] == mode)][feat].mean()
        rf = syn[(syn.group == "refined")  & (syn["mode"] == mode)][feat].mean()
        gap_o, gap_r = o - rv, rf - rv
        pct = (1 - gap_r / gap_o) * 100 if abs(gap_o) > 1e-9 else np.nan
        summ.append({"mode": mode, "feature": feat, "real": round(rv, 3),
                     "orig": round(o, 3), "refined": round(rf, 3),
                     "pct_gap_closed": round(pct, 1)})
summ = pd.DataFrame(summ)
summ.to_csv(f"{X.OUT}/refined_gap_closure.csv", index=False)

print("\nGap closure (synthetic mean averaged over the 5 models):\n", flush=True)
for mode in X.MODES:
    print(f"--- {mode} ---", flush=True)
    print(summ[summ["mode"] == mode][["feature", "real", "orig", "refined",
          "pct_gap_closed"]].to_string(index=False), flush=True)
    print(flush=True)
