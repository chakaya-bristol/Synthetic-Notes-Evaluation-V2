import os, re, glob, random
import numpy as np, pandas as pd, torch
from pathlib import Path
from datasets import Dataset
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, roc_auc_score
from transformers import (AutoTokenizer, AutoModelForSequenceClassification,
                          TrainingArguments, Trainer)

os.environ["TRANSFORMERS_ALLOW_UNSAFE_DESERIALIZATION"] = "1"

MODEL_NAME = "emilyalsentzer/Bio_ClinicalBERT"
PROC = Path("/projects/b6v/processed")
OUT  = Path("/projects/b6v/results")
OUT.mkdir(parents=True, exist_ok=True)

N_REAL  = 1000
MAX_LEN = 512
SEED    = 42
MODES   = ["freegen", "rewrite"]

# ClinicalBERT structure-stripper (identical to the thesis version)
def strip_structure(text):
    text = str(text)
    # --- strip GPT-OSS harmony chat/reasoning scaffolding that leaked into the note ---
    if "assistantfinal" in text.lower():
        text = re.split(r'(?i)assistantfinal(?:name)?', text, maxsplit=1)[-1]
    text = re.sub(r'(?is)<\|[^|]*\|>', ' ', text)        # literal harmony channel tokens
    text = re.sub(r'(?i)\b(analysiswe|assistantfinal|commentary)\b', ' ', text)
    text = re.sub(r'\*\*', '', text)
    text = re.sub(r'#{1,6}\s*', '', text)
    text = re.sub(r'<?PHI\w*', ' ', text)
    # remove template/header fragments that leaked as detector signal (symmetric for real + synthetic)
    text = re.sub(r'(?i)\b(DOB|D\.?O\.?B\.?|birth ?date)\b', ' ', text)
    text = re.sub(r'(?i)\bdischarge\s+(summary|diagnos[ei]s|condition|disposition|medications?|instructions?)\b', ' ', text)
    text = re.sub(r'(?i)\b(brief\s+)?hospital\s+course\b', ' ', text)
    text = re.sub(r'(?i)\bcourse\s+day\s*\d*\b', ' ', text)
    header_pattern = (
        r'(?im)^\s*(Name|Unit No|Unit Number|Admission Date|Discharge Date|Date of Birth|'
        r'Sex|Gender|Service|Attending|Attending Physician|Allergies|Allergy|'
        r'Followup Instructions|Discharge Disposition):.*$'
    )
    text = re.sub(header_pattern, ' ', text)
    text = re.sub(r'\d{1,2}/\d{1,2}/\d{2,4}', ' ', text)
    return text

# Real notes loaded once (same seed -> same 1000 real notes for every generator)
with open(PROC / "test.txt", "r", encoding="utf-8") as f:
    real_texts = [t.strip() for t in f.read().split("\n<|endoftext|>\n") if t.strip()]
print(f"Loaded {len(real_texts)} real notes", flush=True)

def build_splits(csv_path):
    syn_df = pd.read_csv(csv_path)
    assert "generated_text" in syn_df.columns, f"no generated_text column in {csv_path}"
    random.seed(SEED)
    sampled_real = [strip_structure(t) for t in random.sample(real_texts, N_REAL)]
    syn_texts    = [strip_structure(t) for t in syn_df["generated_text"].astype(str).tolist()]
    texts  = sampled_real + syn_texts
    labels = [0] * N_REAL + [1] * len(syn_texts)
    return train_test_split(texts, labels, test_size=0.2,
                            random_state=SEED, stratify=labels)

def compute_metrics(eval_pred):
    logits, labels = eval_pred
    probs = torch.softmax(torch.tensor(logits), dim=-1)[:, 1].numpy()
    preds = logits.argmax(axis=-1)
    return {"accuracy": (preds == labels).mean(), "auc": roc_auc_score(labels, probs)}

def run(mode, name, csv_path):
    tag = f"{mode}_{name}"
    print(f"\n{'='*60}\nClinicalBERT: Real vs {tag}\n{'='*60}", flush=True)
    tr_x, te_x, tr_y, te_y = build_splits(csv_path)

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME, num_labels=2)

    def tok(batch):
        return tokenizer(batch["text"], truncation=True,
                         padding="max_length", max_length=MAX_LEN)

    train_ds = Dataset.from_dict({"text": tr_x, "label": tr_y}).map(tok, batched=True)
    test_ds  = Dataset.from_dict({"text": te_x, "label": te_y}).map(tok, batched=True)

    args = TrainingArguments(
        output_dir=str(OUT / f"clinicalbert_{tag}"),
        num_train_epochs=3,
        per_device_train_batch_size=8,
        per_device_eval_batch_size=16,
        learning_rate=2e-5,
        weight_decay=0.01,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="auc",
        save_total_limit=1,
        logging_steps=50,
        seed=SEED,
        report_to="none",
    )
    trainer = Trainer(model=model, args=args,
                      train_dataset=train_ds, eval_dataset=test_ds,
                      processing_class=tokenizer, compute_metrics=compute_metrics)
    trainer.train()

    save_dir = str(OUT / f"clinicalbert_{tag}")
    trainer.save_model(save_dir)
    tokenizer.save_pretrained(save_dir)
    print(f"Saved model to {save_dir}", flush=True)

    preds_out = trainer.predict(test_ds)
    probs = torch.softmax(torch.tensor(preds_out.predictions), dim=-1)[:, 1].numpy()
    preds = preds_out.predictions.argmax(axis=-1)
    print(classification_report(te_y, preds, target_names=["Real", "Synthetic"]))
    auc = roc_auc_score(te_y, probs)
    print(f"AUC-ROC: {auc:.4f}", flush=True)

    pd.DataFrame({"text": te_x, "true_label": te_y,
                  "pred_label": preds, "prob_synthetic": probs}).to_csv(
        OUT / f"clinicalbert_preds_{tag}.csv", index=False)
    return {"mode": mode, "generator": name, "auc": float(auc),
            "accuracy": float((preds == np.array(te_y)).mean())}

if __name__ == "__main__":
    import sys
    ONLY = set(sys.argv[1:])          # optional: retrain only these generators, e.g. "gptoss"
    all_results = []
    for mode in MODES:
        csvs = sorted(glob.glob(str(PROC / f"synthetic_{mode}_*.csv")))
        print(f"\n[{mode}] {len(csvs)} file(s): {[Path(p).name for p in csvs]}", flush=True)
        for p in csvs:
            name = Path(p).stem.replace(f"synthetic_{mode}_", "")
            if ONLY and name not in ONLY:
                continue
            all_results.append(run(mode, name, Path(p)))

    # when filtering, write a separate summary so the full one isn't clobbered
    summary = pd.DataFrame(all_results)
    out_name = "clinicalbert_summary.csv" if not ONLY else f"clinicalbert_summary_{'_'.join(sorted(ONLY))}.csv"
    summary.to_csv(OUT / out_name, index=False)
    print(f"\nSummary ({out_name}):\n", summary, flush=True)