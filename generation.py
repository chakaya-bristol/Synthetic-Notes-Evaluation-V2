import os, sys, random
import pandas as pd
from pathlib import Path
from vllm import LLM, SamplingParams

MODEL_NAME = sys.argv[1]                        # folder under /projects/b6v/models/
TAG        = sys.argv[2]                        # e.g. phi-4
MODE       = sys.argv[3]                        # "freegen" or "rewrite"
TP = int(os.environ.get("TP_SIZE", "1"))
PP = int(os.environ.get("PP_SIZE", "1"))

MODEL_PATH = f"/projects/b6v/models/{MODEL_NAME}"
TRAIN_PATH = "/projects/b6v/processed/train.txt"
OUT        = f"/projects/b6v/processed/synthetic_{MODE}_{TAG}.csv"
N = 1000
N_EXAMPLES = 3
CHUNK = 100

with open(TRAIN_PATH, encoding="utf-8") as f:
    train_texts = [t.strip() for t in f.read().split("\n<|endoftext|>") if t.strip()]
random.seed(42)

def freegen_messages(examples):
    msgs = [{"role": "system", "content": (
        "You are a clinical documentation assistant specialising in hospital discharge summaries. "
        "You will be shown real examples of discharge summaries and must generate a new one "
        "that follows the same structure, style, clinical terminology, and level of detail. "
        "Use <PHI> as a placeholder wherever patient-identifiable information would appear. "
        "Do not use markdown formatting such as ** or ### — use plain text only.")}]
    for i, ex in enumerate(examples):
        msgs.append({"role": "user", "content": f"Here is example discharge summary {i+1}:\n\n{ex[:1500]}"})
        msgs.append({"role": "assistant", "content": "Understood. I have reviewed this discharge summary."})
    msgs.append({"role": "user", "content": (
        "Now generate a completely new discharge summary in the same format and style as the examples above. "
        "It should be realistic and clinically plausible, with appropriate sections including "
        "Chief Complaint, History of Present Illness, Past Medical History, Physical Exam, "
        "Pertinent Results, Brief Hospital Course, Discharge Medications, and Discharge Instructions. "
        "Use plain text formatting only, no markdown.")})
    return msgs

def rewrite_messages(real_note):
    return [
        {"role": "system", "content": (
            "You are a clinical documentation assistant. You will be given a real hospital "
            "discharge summary. Rewrite it in different words while preserving ALL clinical "
            "content exactly: the same diagnoses, findings, medications, doses, lab values "
            "and the same overall structure and section order. Change only the phrasing and "
            "sentence construction — do not add, remove or alter any clinical fact. "
            "Keep <PHI> placeholders wherever they appear. Use plain text only, no markdown.")},
        {"role": "user", "content": (
            "Rewrite the following discharge summary, preserving all clinical content and "
            "keeping <PHI> placeholders:\n\n" + real_note[:4000])},
    ]

# ---- build the full work list deterministically, then resume ----
if MODE == "rewrite":
    targets = random.sample(train_texts, N)                 # real notes to rewrite
    batches = [rewrite_messages(t) for t in targets]
    max_tokens = 1024
else:
    example_pool = random.sample(train_texts, 200)
    batches = [freegen_messages(random.sample(example_pool, N_EXAMPLES)) for _ in range(N)]
    targets = [None] * N
    max_tokens = 800

done = len(pd.read_csv(OUT)) if Path(OUT).exists() else 0
if done: print(f"Resuming from {done}", flush=True)

# Mistral Large 3 ships in native Mistral format; the others are standard HF format
mistral_kwargs = {}
if "mistral" in MODEL_NAME.lower():
    mistral_kwargs = dict(
        config_format="mistral",
        load_format="mistral",
        tokenizer_mode="mistral",
    )

llm = LLM(model=MODEL_PATH, tensor_parallel_size=TP, pipeline_parallel_size=PP,
          distributed_executor_backend=("ray" if PP > 1 else "mp"),
          dtype="auto", trust_remote_code=True, gpu_memory_utilization=0.90,
          max_model_len=8192, enforce_eager=True, **mistral_kwargs)

sp = SamplingParams(temperature=0.7, top_p=0.85, repetition_penalty=1.15, max_tokens=max_tokens)

for start in range(done, N, CHUNK):
    end = min(start + CHUNK, N)
    outs = llm.chat(batches[start:end], sp)
    rows = []
    for j, o in enumerate(outs):
        text = o.outputs[0].text.strip()
        if MODE == "rewrite":
            rows.append({"original_text": targets[start + j], "generated_text": text})
        else:
            rows.append({"generated_text": text})
    df = pd.DataFrame(rows)
    df = df[df["generated_text"].str.strip() != ""]
    df.to_csv(OUT, mode="a", header=not Path(OUT).exists(), index=False)
    print(f"Saved {end}/{N}", flush=True)

print(f"Done: {OUT}", flush=True)