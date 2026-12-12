"""Step 2 (GPU): base-model rollouts.

Runs Qwen/Qwen3.5-4B (no fine-tuning) over the prompts from make_rollout_set.py:
  - WebLoc-Bench test rows: 1 greedy answer        -> base-model baseline
  - training rows: N answers at temperature 0.8    -> RL rollouts (the "rejected" side of DPO pairs)
With TEST_ONLY=1: N sampled answers per test row instead (candidates for checker-guided best-of-N).
Every answer is scored with bhasha/verify.py. Resumable: rows already in the output are skipped.

Run (from the repo root, on a GPU):
    python pipeline/rollouts/rollout_gpu.py

Env:
  PROMPTS    prompts file          default data/rollouts/rollout_prompts.jsonl
  OUT_DIR    output folder         default out/  -> OUT_DIR/rollouts.jsonl, OUT_DIR/log.txt
  N_SAMPLES  answers per train row default 4
  TEST_ONLY  1 = only test rows, N_SAMPLES each
  SHARD      "k/n": take every n-th row starting at k (one process per GPU)
  LIMIT      only the first LIMIT rows (smoke test)
  BUDGET_H   stop after this many hours (default 10.5, under Kaggle's 12 h limit)
  SYNC_REPO  optional HF dataset repo: upload the output every 5 minutes (needs HF_TOKEN)
  DATA_DIR   legacy Kaggle-dataset layout: a folder holding rollout_prompts.jsonl and bhasha/
"""
import json
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA_DIR = os.environ.get("DATA_DIR")
sys.path.insert(0, DATA_DIR or ROOT)

MODEL = "Qwen/Qwen3.5-4B"
PROMPTS = os.environ.get("PROMPTS") or (f"{DATA_DIR}/rollout_prompts.jsonl" if DATA_DIR
                                        else os.path.join(ROOT, "data/rollouts/rollout_prompts.jsonl"))
OUT_DIR = os.environ.get("OUT_DIR", "out")
N_SAMPLES = int(os.environ.get("N_SAMPLES", "4"))
LIMIT = int(os.environ.get("LIMIT", "0"))
BUDGET = float(os.environ.get("BUDGET_H", "10.5")) * 3600
SYNC_REPO = os.environ.get("SYNC_REPO")
T0 = time.time()


def log(*a):
    msg = f"[{time.time() - T0:7.0f}s] " + " ".join(str(x) for x in a)
    print(msg, flush=True)
    LOG.write(msg + "\n")


def out_of_time():
    return time.time() - T0 > BUDGET


_last_sync = [0.0]


def sync(force=False):
    if not SYNC_REPO or not (force or time.time() - _last_sync[0] > 300):
        return
    from huggingface_hub import HfApi
    for f in ("rollouts.jsonl", "log.txt"):
        if os.path.exists(f"{OUT_DIR}/{f}"):
            HfApi().upload_file(path_or_fileobj=f"{OUT_DIR}/{f}", path_in_repo=f"output/{f}",
                                repo_id=SYNC_REPO, repo_type="dataset")
    _last_sync[0] = time.time()


def write(r, outs, fout):
    samples = [{"text": t, "score": score(r["source"], t, r["lang"], r["reference"]).asdict()} for t in outs]
    fout.write(json.dumps({**r, "samples": samples}, ensure_ascii=False) + "\n")


def run_vllm(rows):
    from vllm import LLM, SamplingParams

    llm = LLM(MODEL, dtype="float16", tensor_parallel_size=torch.cuda.device_count(),
              max_model_len=4096, gpu_memory_utilization=0.92, max_num_seqs=128,
              limit_mm_per_prompt={"image": 0, "video": 0})
    log("vllm model loaded")
    plan = [("test", N_SAMPLES, 0.8)] if os.environ.get("TEST_ONLY") else [("test", 1, 0.0), ("train", N_SAMPLES, 0.8)]
    for split, n, temp in plan:
        part = [r for r in rows if r["split"] == split]
        sp = SamplingParams(n=n, temperature=temp, top_p=0.95 if temp else 1.0, max_tokens=768)
        for i in range(0, len(part), 1024):
            if out_of_time():
                log("time budget reached")
                return
            chunk = part[i:i + 1024]
            t = time.time()
            res = llm.chat([messages(r["source"], r["lang"]) for r in chunk], sp,
                           chat_template_kwargs={"enable_thinking": False}, use_tqdm=False)
            with open(OUT, "a", encoding="utf-8") as f:
                for r, o in zip(chunk, res):
                    write(r, [c.text.strip() for c in o.outputs], f)
            toks = sum(len(c.token_ids) for o in res for c in o.outputs)
            log(f"{split} {i + len(chunk)}/{len(part)}  {toks / (time.time() - t):.0f} tok/s")
            sync()


def run_hf(rows):
    """Fallback when vLLM can't run (old GPU / fp16 issues): slower, transformers generate()."""
    from transformers import AutoModelForImageTextToText, AutoProcessor

    tok = AutoProcessor.from_pretrained(MODEL).tokenizer
    tok.padding_side = "left"
    model = AutoModelForImageTextToText.from_pretrained(MODEL, torch_dtype=torch.float16, device_map="auto")
    log("hf model loaded")
    for split, n, temp in [("test", 1, 0.0), ("train", 2, 0.8)]:
        part = [r for r in rows if r["split"] == split]
        for i in range(0, len(part), 32):
            if out_of_time():
                log("time budget reached")
                return
            chunk = part[i:i + 32]
            texts = [tok.apply_chat_template(messages(r["source"], r["lang"]), tokenize=False,
                                             add_generation_prompt=True, enable_thinking=False) for r in chunk]
            enc = tok(texts, return_tensors="pt", padding=True).to(model.device)
            with torch.no_grad():
                gen = model.generate(**enc, max_new_tokens=512, do_sample=temp > 0, temperature=temp or None,
                                     top_p=0.95 if temp else None, num_return_sequences=n)
            dec = tok.batch_decode(gen[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
            with open(OUT, "a", encoding="utf-8") as f:
                for j, r in enumerate(chunk):
                    write(r, [d.strip() for d in dec[j * n:(j + 1) * n]], f)
            log(f"{split} {i + len(chunk)}/{len(part)} (hf)")
            sync()


if __name__ == "__main__":
    os.makedirs(OUT_DIR, exist_ok=True)
    LOG = open(f"{OUT_DIR}/log.txt", "a", buffering=1)
    OUT = f"{OUT_DIR}/rollouts.jsonl"

    import torch  # noqa: E402
    from bhasha.prompt import messages  # noqa: E402
    from bhasha.verify import score  # noqa: E402

    log("gpus:", [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())])
    rows = [json.loads(l) for l in open(PROMPTS, encoding="utf-8")]
    rows.sort(key=lambda r: r["split"] != "test")  # test rows first: the baseline is the priority
    if LIMIT:
        rows = rows[:LIMIT]
    if os.environ.get("SHARD"):
        k, n = map(int, os.environ["SHARD"].split("/"))
        rows = rows[k::n]
    if os.path.exists(OUT):
        done = {(d["id"], d["split"]) for d in map(json.loads, open(OUT, encoding="utf-8"))}
        rows = [r for r in rows if (r["id"], r["split"]) not in done]
    log("rows to run:", len(rows))

    try:
        run_vllm(rows)
    except Exception as e:  # T4 / fp16 / new-architecture problems -> slower but safe path
        log("vLLM failed:", type(e).__name__, str(e)[:500])
        run_hf(rows)
    log("finished")
    sync(force=True)
