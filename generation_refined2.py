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
        "You are writing a COMPLETE hospital discharge summary that reads exactly like the real example "
        "notes shown to you. Match their register closely rather than following rigid style rules. "
        "Write in natural, connected clinical language as the examples do: keep ordinary articles and "
        "verbs ('the', 'a', 'was', 'were', 'is') at the rate the examples use them. Do NOT strip articles "
        "or compress the note into bare telegraphic fragments. "
        "Use clinical abbreviations only where the example notes use them, not forced into every line. "
        "Produce a long, thorough note covering every section in full (chief complaint, HPI, past medical "
        "history, medications on admission, allergies, hospital course, pertinent labs and imaging, "
        "procedures, discharge diagnoses, discharge medications, discharge condition, follow-up), at a "
        "length comparable to the examples. "
        "Capitalise only section headers and standard acronyms; keep the rest in normal case. "
        "Write the clinical narrative in the third person, but where the examples give patient-facing "
        "discharge instructions, keep that direct 'you'/'your' phrasing as real notes do. "
        "Reuse terminology the way the examples do rather than inventing varied synonyms. "
        "Use <PHI> wherever identifiers would appear. Plain text only, no markdown, no preamble or commentary.")}]
    for i, ex in enumerate(examples):
        msgs.append({"role": "user", "content": f"Here is example discharge summary {i+1}:\n\n{ex[:1500]}"})
        msgs.append({"role": "assistant", "content": "Understood. I have reviewed this discharge summary."})
    msgs.append({"role": "user", "content": (
        "Now write a new, complete discharge summary that reads like these examples: natural clinical "
        "register with ordinary articles and verbs kept, abbreviations only where the examples use them, "
        "full-length and covering every section, normal capitalisation apart from headers and acronyms, "
        "third-person narrative with patient-facing discharge instructions where appropriate. Plain text only.")})
    return msgs


def rewrite_messages(real_note):
    return [
        {"role": "system", "content": (
            "Rewrite the hospital discharge summary below. Preserve ALL clinical content exactly: same "
            "diagnoses, findings, medications, doses, lab values, and the same structure, section order, "
            "length and completeness; do not shorten or drop sections. "
            "Reword it so it still reads like a real clinician's note in natural register: keep ordinary "
            "articles and verbs ('the', 'a', 'was', 'were', 'is') rather than stripping them, and do not "
            "compress into bare telegraphic fragments. Use abbreviations only where natural, not forced. "
            "Capitalise only section headers and standard acronyms. Write the narrative in the third person "
            "but keep patient-facing 'you'/'your' phrasing in any discharge instructions, as real notes do. "
            "Keep <PHI> placeholders. Plain text only, no markdown.")},
        {"role": "user", "content": (
            "Rewrite this discharge summary, same clinical content, same length and completeness, natural "
            "clinical register (keep articles and verbs, abbreviations only where natural):\n\n" + real_note[:8000])},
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