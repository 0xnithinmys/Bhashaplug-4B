"""Step 5a: run a hosted Adaption model over a pairs file and score every output.

Used for the baselines (qwen3.5-397b, the base 4B) and for the 397B teacher translations used in round 4.

Usage: python -m pipeline.evaluate.eval_hosted MODEL [--in data/pairs/test.jsonl] [--out results/x.jsonl] [--workers 8]
Resumable: rows already in the output file are skipped.
"""
import argparse
import json
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

from dotenv import load_dotenv
from adaption import Adaption

from bhasha.prompt import messages
from bhasha.verify import score
from bhasha.report import print_table

EXTRA = {"qwen3.5-397b": {"reasoning_effort": "none"}}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--in", dest="inp", default="data/pairs/test.jsonl")
    ap.add_argument("--out")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--temperature", type=float, default=0.2)
    a = ap.parse_args()
    out = a.out or f"results/{a.model}.jsonl"
    os.makedirs(os.path.dirname(out), exist_ok=True)

    load_dotenv(".env")
    client = Adaption(max_retries=5)
    rows = [json.loads(l) for l in open(a.inp, encoding="utf-8")]
    done = set()
    if os.path.exists(out):
        done = {json.loads(l)["id"] for l in open(out, encoding="utf-8")}
    todo = [r for r in rows if r["id"] not in done]
    print(f"{a.model}: {len(todo)} to run ({len(done)} already done)")

    lock = threading.Lock()
    usage = {"in": 0, "out": 0, "cost": 0.0}

    def run(r):
        resp = client.chat.completions.create(
            model=a.model, messages=messages(r["source"], r["lang"]),
            temperature=a.temperature, max_tokens=1024, extra_body=EXTRA.get(a.model),
        )
        text = (resp.choices[0].message.content or "").strip()
        u = resp.usage
        return r, text, (u.prompt_tokens if u else 0), (u.completion_tokens if u else 0)

    t0 = time.time()
    with open(out, "a", encoding="utf-8") as f, ThreadPoolExecutor(a.workers) as ex:
        futs = [ex.submit(run, r) for r in todo]
        for i, fut in enumerate(as_completed(futs), 1):
            try:
                r, text, tin, tout = fut.result()
            except Exception as e:  # keep going; rerun later resumes
                print("  error:", type(e).__name__, str(e)[:200])
                continue
            s = score(r["source"], text, r["lang"], r.get("reference"))
            with lock:
                usage["in"] += tin; usage["out"] += tout
                f.write(json.dumps({**r, "model": a.model, "output": text, "score": s.asdict()},
                                   ensure_ascii=False) + "\n")
                if i % 200 == 0:
                    f.flush()
                    print(f"  {i}/{len(todo)}  {time.time()-t0:.0f}s  tokens in={usage['in']} out={usage['out']}")
    print(f"done in {time.time()-t0:.0f}s; tokens in={usage['in']} out={usage['out']}")
    print_table(out)


if __name__ == "__main__":
    main()
