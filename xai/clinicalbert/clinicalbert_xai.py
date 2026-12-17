"""
ClinicalBERT token-level XAI, batched over every fine-tuned detector.

For each clinicalbert_<tag> model (tag = <mode>_<name>) it:
  Q1 global : token-level SHAP aggregated over a sample of notes, ranked
              toward-synthetic / toward-real  -> cbert_tokens_global_<tag>.csv
  Q3 local  : SHAP text heatmaps (HTML) for a confident-synthetic note, a
              confident-real note, and up to two misclassified notes

Each model is loaded ONCE and its SHAP explainer reused for both Q1 and Q3
(the thesis ran these as two separate scripts, loading every model twice).

Auto-discovers tags from clinicalbert_preds_*.csv in RESULTS_DIR. Pass tags
as arguments to run a subset, e.g.:
  python clinicalbert_xai.py freegen_mistral rewrite_mistral rewrite_llama
"""
import os, re, sys, glob
import numpy as np
import pandas as pd
import torch
import shap
from collections import defaultdict

os.environ["TRANSFORMERS_ALLOW_UNSAFE_DESERIALIZATION"] = "1"
from transformers import AutoTokenizer, AutoModelForSequenceClassification, pipeline

RESULTS   = os.environ.get("RESULTS_DIR", "/projects/b6v/results")
GLOBAL_N  = int(os.environ.get("GLOBAL_N", "150"))     # notes sampled for Q1
DO_GLOBAL = os.environ.get("DO_GLOBAL", "1") == "1"    # set 0 to skip the slow Q1 pass
DO_LOCAL  = os.environ.get("DO_LOCAL", "1") == "1"


def shap_to_html(tokens, values, title):
    """Hand-built token-span heatmap — no matplotlib, works on any compute node."""
    vmax = max(1e-9, float(np.abs(values).max()))
    spans = []
    for tokstr, v in zip(tokens, values):
        a = min(1.0, abs(float(v)) / vmax)
        color = f"rgba(220,50,50,{a:.3f})" if v >= 0 else f"rgba(50,90,200,{a:.3f})"
        safe = tokstr.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
        spans.append(f'<span style="background:{color};padding:1px 2px;border-radius:2px">{safe}</span>')
    return (f"<html><head><meta charset='utf-8'><title>{title}</title></head>"
            f"<body style='font-family:ui-monospace,monospace;line-height:2.1;max-width:920px;margin:24px'>"
            f"<h3>{title}</h3>"
            f"<p style='color:#777'>red = pushes toward SYNTHETIC, blue = toward REAL</p>"
            f"<div>{' '.join(spans)}</div></body></html>")


# strip_structure — byte-identical to clinicalbert.py (the BERT training stripper)
def strip_structure(text):
    text = str(text)
    # --- strip GPT-OSS harmony chat/reasoning scaffolding that leaked into the note ---
    if "assistantfinal" in text.lower():
        text = re.split(r'(?i)assistantfinal(?:name)?', text, maxsplit=1)[-1]
    text = re.sub(r'(?is)<\|[^|]*\|>', ' ', text)
    text = re.sub(r'(?i)\b(analysiswe|assistantfinal|commentary)\b', ' ', text)
    text = re.sub(r'\*\*', '', text)
    text = re.sub(r'#{1,6}\s*', '', text)
    text = re.sub(r'<?PHI\w*', ' ', text)
    # remove template/header fragments that leaked as detector signal (symmetric for real + synthetic)
    text = re.sub(r'(?i)\b(DOB|D\.?O\.?B\.?|birth ?date)\b', ' ', text)
    text = re.sub(r'(?i)\bdischarge\s+(summary|diagnos[ei]s|condition|disposition|medications?|instructions?)\b', ' ', text)
    text = re.sub(r'(?i)\b(brief\s+)?hospital\s+course\b', ' ', text)
    text = re.sub(r'(?i)\bcourse\s+day\s*\d*\b', ' ', text)
    text = re.sub(
        r'(?im)^\s*(Name|Unit No|Unit Number|Admission Date|Discharge Date|Date of Birth|'
        r'Sex|Gender|Service|Attending|Attending Physician|Allergies|Allergy|'
        r'Followup Instructions|Discharge Disposition):.*$', ' ', text)
    text = re.sub(r'\d{1,2}/\d{1,2}/\d{2,4}', ' ', text)
    return text


def discover_tags():
    tags = []
    for p in sorted(glob.glob(f"{RESULTS}/clinicalbert_preds_*.csv")):
        tag = os.path.basename(p)[len("clinicalbert_preds_"):-len(".csv")]
        if os.path.isdir(f"{RESULTS}/clinicalbert_{tag}"):
            tags.append(tag)
    return tags


def run_tag(tag):
    ckpt  = f"{RESULTS}/clinicalbert_{tag}"
    preds = f"{RESULTS}/clinicalbert_preds_{tag}.csv"
    print(f"\n{'='*60}\n{tag}\n  model: {ckpt}\n{'='*60}", flush=True)

    tok = AutoTokenizer.from_pretrained(ckpt)
    model = AutoModelForSequenceClassification.from_pretrained(ckpt).eval()
    dev = 0 if torch.cuda.is_available() else -1
    if dev == 0:
        model = model.cuda()
    clf = pipeline("text-classification", model=model, tokenizer=tok,
                   device=dev, top_k=None, truncation=True, max_length=512)
    explainer = shap.Explainer(clf)                   # built once, used for Q1 + Q3

    pr = pd.read_csv(preds)
    pr["input"] = pr["text"].map(strip_structure)

    # ---------- Q1: global token importance ----------
    if DO_GLOBAL:
        sample = pr.sample(min(GLOBAL_N, len(pr)), random_state=42)
        sv = explainer(sample["input"].tolist())
        agg = defaultdict(list)
        for row in sv:
            vals = row.values[:, 1] if row.values.ndim > 1 else row.values
            for tokstr, v in zip(row.data, vals):
                t = tokstr.strip().lower()
                if t:
                    agg[t].append(float(v))
        ranked = sorted(((np.mean(v), t, len(v)) for t, v in agg.items() if len(v) >= 5),
                        reverse=True)
        print(f"--- {tag}: toward SYNTHETIC ---", flush=True)
        for m, t, n in ranked[:25]:
            print(f"  {t:22s} {m:+.4f} (n={n})")
        print(f"--- {tag}: toward REAL ---", flush=True)
        for m, t, n in ranked[-25:]:
            print(f"  {t:22s} {m:+.4f} (n={n})")
        pd.DataFrame(ranked, columns=["mean_shap", "token", "count"]).to_csv(
            f"{RESULTS}/cbert_tokens_global_{tag}.csv", index=False)
        print(f"saved cbert_tokens_global_{tag}.csv", flush=True)

    # ---------- Q3: local token heatmaps (hand-built HTML, no matplotlib) ----------
    if DO_LOCAL:
        picks = pd.concat([
            pr[(pr.true_label == 1) & (pr.pred_label == 1)].nlargest(1, "prob_synthetic"),
            pr[(pr.true_label == 0) & (pr.pred_label == 0)].nsmallest(1, "prob_synthetic"),
            pr[pr.true_label != pr.pred_label].head(2),
        ])
        if len(picks):
            sv2 = explainer(picks["input"].tolist())
            for k, (_, row) in enumerate(picks.iterrows()):
                vals = sv2[k].values[:, 1] if sv2[k].values.ndim > 1 else sv2[k].values
                title = f"{tag} — true={row.true_label} pred={row.pred_label} P_syn={row.prob_synthetic:.3f}"
                html = shap_to_html(sv2[k].data, vals, title)
                fn = (f"{RESULTS}/cbert_tokens_{tag}_{k}"
                      f"_true{row.true_label}_pred{row.pred_label}.html")
                with open(fn, "w") as fh:
                    fh.write(html)
                print(f"  saved {os.path.basename(fn)}  (P_syn={row.prob_synthetic:.3f})", flush=True)

    del model, clf, explainer
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def main():
    tags = sys.argv[1:] or discover_tags()
    if not tags:
        sys.exit(f"No clinicalbert models found in {RESULTS}")
    print("Tags:", tags, flush=True)
    for tag in tags:
        try:
            run_tag(tag)
        except Exception as e:
            print(f"!! {tag} failed: {e}", flush=True)
    print("\nDone.", flush=True)


if __name__ == "__main__":
    main()