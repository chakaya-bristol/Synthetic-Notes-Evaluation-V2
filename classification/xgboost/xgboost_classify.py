import re, os, glob, random, joblib
import numpy as np, pandas as pd
from scipy.sparse import hstack, csr_matrix
from xgboost import XGBClassifier
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import roc_auc_score, accuracy_score, f1_score

PROC = "/projects/b6v/processed"
OUT  = "/projects/b6v/results"
os.makedirs(OUT, exist_ok=True)
SEED   = 42
N_REAL = 1000
MODES  = ["freegen", "rewrite"]

# Real notes (test split)
with open(f"{PROC}/test.txt", encoding="utf-8") as f:
    real_texts = [t.strip() for t in f.read().split("\n<|endoftext|>\n") if t.strip()]
print(f"Loaded {len(real_texts)} real notes", flush=True)

# XGBoost structure-stripper (identical to the thesis version; richer than the BERT one)
def strip_structure(text):
    text = str(text)
    # --- strip GPT-OSS harmony chat/reasoning scaffolding that leaked into the note ---
    if "assistantfinal" in text.lower():
        text = re.split(r'(?i)assistantfinal(?:name)?', text, maxsplit=1)[-1]
    text = re.sub(r'(?is)<\|[^|]*\|>', ' ', text)        # literal harmony channel tokens
    text = re.sub(r'(?i)\b(analysiswe|assistantfinal|commentary)\b', ' ', text)
    text = re.sub(r'<?PHI\w*', ' ', text)
    text = re.sub(r'\*\*', '', text)
    text = re.sub(r'#{1,6}\s*', '', text)
    # remove template/header fragments that leaked as detector signal (symmetric for real + synthetic)
    text = re.sub(r'(?i)\b(DOB|D\.?O\.?B\.?|birth ?date)\b', ' ', text)
    text = re.sub(r'(?i)\bdischarge\s+(summary|diagnos[ei]s|condition|disposition|medications?|instructions?)\b', ' ', text)
    text = re.sub(r'(?i)\b(brief\s+)?hospital\s+course\b', ' ', text)
    text = re.sub(r'(?i)\bcourse\s+day\s*\d*\b', ' ', text)
    header_pattern = (
        r'(?im)^\s*(Name|Unit No|Unit Number|Admission Date|Discharge Date|Date of Birth|Sex|'
        r'Gender|Service|Attending|Attending Physician|Allergies|Allergy|Followup Instructions|'
        r'Discharge Disposition):.*$')
    text = re.sub(header_pattern, ' ', text)
    clinical = (r'(?i)(Chief Complaint|History of Present Illness|Past Medical History|'
                r'Physical Exam|Social History|Family History|Pertinent Results|'
                r'Brief Hospital Course|Discharge Medications|Discharge Instructions|'
                r'Discharge Diagnosis|Discharge Condition|Medications on Admission|'
                r'Major Surgical or Invasive Procedure)\s*:?')
    text = re.sub(clinical, ' ', text)
    labels = (r'(?i)\b(Sex|Service|Unit No|Unit Number|Admission Date|Discharge Date|'
              r'Date of Birth|Birth|Attending|Disposition|Followup|Admission)\b')
    text = re.sub(labels, ' ', text)
    text = re.sub(r'\d{1,2}/\d{1,2}/\d{2,4}', ' ', text)
    text = re.sub(r'\s+', ' ', text)
    return text

CONNECTORS = ["however","furthermore","additionally","moreover","therefore",
              "consequently","subsequently","notably","overall","importantly","specifically"]

def extract_features(text):
    text=str(text); sents=[s for s in re.split(r'[.!?]',text) if s.strip()]
    sl=[len(s.split()) for s in sents]; words=text.split(); nw=len(words) or 1; nc=len(text) or 1; tl=text.lower()
    f={}
    f["word_count"]=len(words); f["sentence_count"]=len(sents)
    f["avg_sentence_length"]=np.mean(sl) if sl else 0
    f["sentence_length_std"]=np.std(sl) if len(sl)>1 else 0
    f["sentence_length_cv"]=f["sentence_length_std"]/f["avg_sentence_length"] if f["avg_sentence_length"]>0 else 0
    f["vocab_richness"]=len(set(w.lower() for w in words))/nw
    f["uppercase_word_ratio"]=sum(1 for w in words if w.isupper())/nw
    f["comma_density"]=text.count(",")/nc*1000; f["colon_density"]=text.count(":")/nc*1000
    f["semicolon_density"]=text.count(";")/nc*1000; f["paren_density"]=text.count("(")/nc*1000
    syll=sum(max(1,len(re.findall(r'[aeiouyAEIOUY]+',w))) for w in words)
    f["flesch"]=206.835-1.015*(nw/max(1,len(sents)))-84.6*(syll/nw)
    f["connector_density"]=sum(tl.count(c) for c in CONNECTORS)/nw*100
    return f

def build_dataset(synthetic_df, n_real=N_REAL, seed=SEED):
    random.seed(seed)
    sampled_real = random.sample(real_texts, n_real)
    texts  = sampled_real + synthetic_df["generated_text"].astype(str).tolist()
    labels = [0]*n_real + [1]*len(synthetic_df)
    return texts, labels

def _xgb():
    return XGBClassifier(n_estimators=300, max_depth=3, learning_rate=0.05,
                         subsample=0.8, colsample_bytree=0.3,
                         reg_alpha=1.0, reg_lambda=2.0,
                         eval_metric="logloss", random_state=SEED)

def cross_validate(texts, labels, name, n_splits=5):
    texts = np.array(texts, dtype=object); labels = np.array(labels)
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=SEED)
    aucs, accs = [], []
    for tr, te in skf.split(texts, labels):
        trx, tex = texts[tr], texts[te]; trY, teY = labels[tr], labels[te]
        trc = [strip_structure(t) for t in trx]; tec = [strip_structure(t) for t in tex]
        tfidf = TfidfVectorizer(max_features=500, min_df=5, ngram_range=(1,2), sublinear_tf=True)
        Xtr_t = tfidf.fit_transform(trc); Xte_t = tfidf.transform(tec)
        # hand-crafted features on RAW text (style/structure is signal here)
        htr = pd.DataFrame([extract_features(t) for t in trx])
        hte = pd.DataFrame([extract_features(t) for t in tex])
        Xtr = hstack([Xtr_t, csr_matrix(htr.values)]); Xte = hstack([Xte_t, csr_matrix(hte.values)])
        clf = _xgb(); clf.fit(Xtr, trY)
        prob = clf.predict_proba(Xte)[:,1]; pred = (prob>=0.5).astype(int)
        aucs.append(roc_auc_score(teY, prob)); accs.append(accuracy_score(teY, pred))
    print(f"{name:24s} AUC {np.mean(aucs):.3f} ± {np.std(aucs):.3f}   "
          f"Acc {np.mean(accs):.3f} ± {np.std(accs):.3f}", flush=True)
    return {"generator": name, "auc_mean": float(np.mean(aucs)), "auc_std": float(np.std(aucs)),
            "acc_mean": float(np.mean(accs)), "acc_std": float(np.std(accs))}

def fit_and_bundle(texts, labels, tag):
    # single clean split for the XAI bundle; tf-idf on stripped text, hand features on RAW
    tr_x, te_x, tr_y, te_y = train_test_split(texts, labels, test_size=0.2,
                                              random_state=SEED, stratify=labels)
    tr_clean = [strip_structure(t) for t in tr_x]; te_clean = [strip_structure(t) for t in te_x]
    tfidf = TfidfVectorizer(max_features=500, min_df=5, ngram_range=(1,2), sublinear_tf=True)
    Xtr_t = tfidf.fit_transform(tr_clean); Xte_t = tfidf.transform(te_clean)
    htr = pd.DataFrame([extract_features(t) for t in tr_x])
    hte = pd.DataFrame([extract_features(t) for t in te_x])
    hand_names = list(htr.columns)
    feat_names = tfidf.get_feature_names_out().tolist() + hand_names
    Xtr = hstack([Xtr_t, csr_matrix(htr.values)]).tocsr()
    Xte = hstack([Xte_t, csr_matrix(hte.values)]).tocsr()
    clf = _xgb(); clf.fit(Xtr, tr_y)
    prob = clf.predict_proba(Xte)[:,1]; pred = (prob>=0.5).astype(int)
    print(f"  [{tag}] holdout AUC {roc_auc_score(te_y, prob):.4f}  "
          f"Acc {accuracy_score(te_y, pred):.4f}", flush=True)
    joblib.dump({"clf": clf, "tfidf": tfidf, "feat_names": feat_names, "hand_names": hand_names,
                 "Xte": Xte, "te_x": te_x, "te_y": list(te_y),
                 "hte": hte, "htr": htr, "tr_y": list(tr_y),
                 "prob": prob, "pred": pred}, f"{OUT}/xgb_bundle_{tag}.joblib")

if __name__ == "__main__":
    # ---- per (mode, model): CV metric + XAI bundle ----
    results = []
    for mode in MODES:
        for p in sorted(glob.glob(f"{PROC}/synthetic_{mode}_*.csv")):
            name = os.path.basename(p)[len(f"synthetic_{mode}_"):-4]
            df = pd.read_csv(p)
            texts, labels = build_dataset(df)
            r = cross_validate(texts, labels, f"{name}_{mode}"); r["mode"] = mode
            results.append(r)
            fit_and_bundle(texts, labels, f"{mode}_{name}")
    pd.DataFrame(results).to_csv(f"{OUT}/xgb_permodel_summary.csv", index=False)

    # ---- pooled "augmented" (all models + both modes) ----
    syn_rows = []
    for mode in MODES:
        for p in sorted(glob.glob(f"{PROC}/synthetic_{mode}_*.csv")):
            name = os.path.basename(p)[len(f"synthetic_{mode}_"):-4]
            for t in pd.read_csv(p)["generated_text"].astype(str):
                if t.strip():
                    syn_rows.append({"text": t, "source": f"{name}_{mode}", "label": 1})
    n_syn = len(syn_rows)
    real_sample = pd.Series(real_texts).sample(n=n_syn, random_state=SEED).tolist()
    real_rows = [{"text": t, "source": "real", "label": 0} for t in real_sample]
    combined = pd.DataFrame(real_rows + syn_rows).sample(frac=1, random_state=SEED).reset_index(drop=True)
    combined.to_csv(f"{PROC}/augmented_dataset.csv", index=False)
    print("\nPooled source counts:\n", combined["source"].value_counts(), flush=True)
    print("Binary balance:", combined["label"].value_counts().to_dict(), flush=True)

    texts = np.array(combined["text"].tolist(), dtype=object); labels = combined["label"].values
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    aucs, accs, f1s = [], [], []
    for tr, te in skf.split(texts, labels):
        trx, tex = texts[tr], texts[te]; trY, teY = labels[tr], labels[te]
        trc = [strip_structure(t) for t in trx]; tec = [strip_structure(t) for t in tex]
        tfidf = TfidfVectorizer(max_features=500, min_df=5, ngram_range=(1,2), sublinear_tf=True)
        Xtr_t = tfidf.fit_transform(trc); Xte_t = tfidf.transform(tec)
        htr = pd.DataFrame([extract_features(t) for t in trx])
        hte = pd.DataFrame([extract_features(t) for t in tex])
        Xtr = hstack([Xtr_t, csr_matrix(htr.values)]); Xte = hstack([Xte_t, csr_matrix(hte.values)])
        clf = _xgb(); clf.fit(Xtr, trY)
        p = clf.predict_proba(Xte)[:,1]; pr = (p>=0.5).astype(int)
        aucs.append(roc_auc_score(teY, p)); accs.append(accuracy_score(teY, pr)); f1s.append(f1_score(teY, pr))
    print(f"\nPooled real-vs-synthetic (5-fold CV)\n"
          f"  AUC {np.mean(aucs):.4f} ± {np.std(aucs):.4f}\n"
          f"  Acc {np.mean(accs):.4f} ± {np.std(accs):.4f}\n"
          f"  F1  {np.mean(f1s):.4f} ± {np.std(f1s):.4f}", flush=True)
    fit_and_bundle(list(texts), list(labels), "augmented")
    print("Done.", flush=True)