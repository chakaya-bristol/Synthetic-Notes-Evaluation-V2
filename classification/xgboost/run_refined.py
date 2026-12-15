import pandas as pd
import xgboost_classify as X

NEW = [
    "synthetic_freegen_gemma_refined.csv",
    "synthetic_rewrite_gemma_refined.csv",
    "synthetic_freegen_phi-4_refined.csv",
    "synthetic_rewrite_phi-4_refined.csv",
    "synthetic_freegen_gptoss_refined.csv",
    "synthetic_rewrite_gptoss_refined.csv",
    "synthetic_freegen_llama_refined.csv",
    "synthetic_rewrite_llama_refined.csv",
    "synthetic_freegen_mistral_refined.csv",
    "synthetic_rewrite_mistral_refined.csv",
]
rows = []
for fn in NEW:
    base = fn[:-4]
    mode = base.split("_")[1]
    name = base[len(f"synthetic_{mode}_"):]
    df = pd.read_csv(f"{X.PROC}/{fn}")
    texts, labels = X.build_dataset(df)
    r = X.cross_validate(texts, labels, f"{name}_{mode}"); r["mode"] = mode
    rows.append(r)
    X.fit_and_bundle(texts, labels, f"{mode}_{name}")
pd.DataFrame(rows).to_csv(f"{X.OUT}/xgb_permodel_refined.csv", index=False)
print("\nRefined:\n", pd.DataFrame(rows), flush=True)
