import os, pandas as pd
import xgboost_classify as X   # imported, so its __main__ block does NOT run

NEW = [
    "synthetic_rewrite_llama.csv",
    "synthetic_freegen_mistral.csv",
    "synthetic_rewrite_mistral.csv",
]

rows = []
for fn in NEW:
    base = fn[:-4]                     # synthetic_<mode>_<name>
    mode = base.split("_")[1]
    name = base[len(f"synthetic_{mode}_"):]
    df = pd.read_csv(f"{X.PROC}/{fn}")
    texts, labels = X.build_dataset(df)
    r = X.cross_validate(texts, labels, f"{name}_{mode}"); r["mode"] = mode
    rows.append(r)
    X.fit_and_bundle(texts, labels, f"{mode}_{name}")

out = f"{X.OUT}/xgb_permodel_new.csv"
pd.DataFrame(rows).to_csv(out, index=False)
print("\nNew-model results:\n", pd.DataFrame(rows), flush=True)
print("Saved", out, flush=True)
