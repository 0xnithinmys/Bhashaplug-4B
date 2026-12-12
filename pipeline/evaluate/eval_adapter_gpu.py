"""Step 5 (GPU): merge a LoRA adapter into Qwen3.5-4B and evaluate it on WebLoc-Bench.

Greedy decoding with vLLM over all 1,600 test strings, every output scored with bhasha/verify.py.

Run (from the repo root, on a GPU):
    ADAPTER=path/to/adapter NAME=bhashaplug-dpo2 python pipeline/evaluate/eval_adapter_gpu.py

Env:
  ADAPTER   adapter folder (absolute, or relative to WORK_DIR)        required
  NAME      results name, e.g. bhashaplug-dpo2                       required
  TEST      test file                    default data/pairs/test.jsonl
  OUT_DIR   output folder                default out/  -> OUT_DIR/<NAME>.jsonl, OUT_DIR/<NAME>.log
  MERGED    where the merged model goes  default /tmp/merged_<NAME>
  WORK_DIR  legacy Kaggle-dataset layout: holds input/bhasha, eval/test.jsonl and the adapters
"""
import json
import os
import shutil
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
WORK_DIR = os.environ.get("WORK_DIR")
sys.path.insert(0, f"{WORK_DIR}/input" if WORK_DIR else ROOT)

BASE = "Qwen/Qwen3.5-4B"
NAME = os.environ.get("NAME", "")
ADAPTER = os.environ.get("ADAPTER", "")
if WORK_DIR and not os.path.isabs(ADAPTER):
    ADAPTER = os.path.join(WORK_DIR, ADAPTER)
TEST = os.environ.get("TEST") or (f"{WORK_DIR}/eval/test.jsonl" if WORK_DIR else os.path.join(ROOT, "data/pairs/test.jsonl"))
OUT_DIR = os.environ.get("OUT_DIR", "out")
MERGED = os.environ.get("MERGED", f"/tmp/merged_{NAME}")


def merge():
    import torch
    from peft import PeftModel
    from transformers import AutoModelForImageTextToText, AutoProcessor

    tmp = f"/tmp/adapter_{NAME}"  # writable copy (Kaggle inputs are read-only)
    shutil.copytree(ADAPTER, tmp, dirs_exist_ok=True)
    cfg = json.load(open(f"{tmp}/adapter_config.json"))
    cfg["base_model_name_or_path"] = BASE
    json.dump(cfg, open(f"{tmp}/adapter_config.json", "w"))
    base = AutoModelForImageTextToText.from_pretrained(BASE, dtype=torch.float16, device_map="cuda")
    PeftModel.from_pretrained(base, tmp).merge_and_unload().save_pretrained(MERGED, safe_serialization=True)
    AutoProcessor.from_pretrained(BASE).save_pretrained(MERGED)


def main():
    if not ADAPTER or not NAME:
        sys.exit("Set ADAPTER and NAME.")
    if os.environ.get("PHASE") == "merge":
        return merge()
    t0 = time.time()
    os.makedirs(OUT_DIR, exist_ok=True)
    logf = open(f"{OUT_DIR}/{NAME}.log", "a", buffering=1)

    def log(*a):
        m = f"[{time.time() - t0:6.0f}s] " + " ".join(map(str, a))
        print(m, flush=True)
        logf.write(m + "\n")

    from bhasha.prompt import messages
    from bhasha.verify import score

    # 1. Merge in a child process, so its GPU memory is fully released before vLLM starts
    #    (an in-process del/empty_cache left 8.6 GB held and vLLM ran out of memory).
    marker = f"{MERGED}/.done"
    if not os.path.exists(marker):
        shutil.rmtree(MERGED, ignore_errors=True)
        subprocess.run([sys.executable, os.path.abspath(__file__)], env={**os.environ, "PHASE": "merge"}, check=True)
        open(marker, "w").close()
    log("merged + saved")

    # 2. Evaluate with vLLM (greedy).
    from vllm import LLM, SamplingParams

    rows = [json.loads(l) for l in open(TEST, encoding="utf-8")]
    llm = LLM(MERGED, dtype="float16", max_model_len=4096, gpu_memory_utilization=0.92, max_num_seqs=128,
              limit_mm_per_prompt={"image": 0, "video": 0})
    log("vllm loaded")
    res = llm.chat([messages(r["source"], r["lang"]) for r in rows], SamplingParams(temperature=0.0, max_tokens=768),
                   chat_template_kwargs={"enable_thinking": False}, use_tqdm=False)
    out = f"{OUT_DIR}/{NAME}.jsonl"
    with open(out, "w", encoding="utf-8") as f:
        for r, o in zip(rows, res):
            t = o.outputs[0].text.strip()
            f.write(json.dumps({**r, "model": NAME, "output": t,
                                "score": score(r["source"], t, r["lang"], r["reference"]).asdict()},
                               ensure_ascii=False) + "\n")
    sc = [json.loads(l)["score"] for l in open(out, encoding="utf-8")]
    mk = [s for s, r in zip(sc, rows) if r["n_markup"]]
    log(f"code_broken={100 * sum(not s['markup_exact'] for s in mk) / len(mk):.1f}%  "
        f"chrF++={sum(s['chrf'] for s in sc) / len(sc):.1f}  "
        f"wrong_script={100 * sum(s['script_ratio'] < 0.9 for s in sc) / len(sc):.1f}%  "
        f"reward={sum(s['reward'] for s in sc) / len(sc):.3f}")
    log("done")


if __name__ == "__main__":
    main()
