"""Step 5c: checker-guided best-of-N at inference (no reference used for selection).
Candidates per test string: base greedy output + 4 sampled answers (T=0.8, data/rollouts/test_samples4.jsonl)
Selection lives in bhasha/select.py (shared with the server).
Selection: maximise reference-free reward (code exact, brands, script, no preamble), tie-break by MBR
(average chrF++ against the other candidates = consensus). Then score the pick against the reference.

Run:  python -m pipeline.evaluate.eval_bestofn [results/bhashaplug-dpo2.jsonl]   (extra candidates, optional)
      OUT=results/bestofn-r4.jsonl python -m pipeline.evaluate.eval_bestofn results/bhashaplug-dpo2.jsonl results/bhashaplug-dpo4.jsonl
"""
import ast, json, os, sys
from bhasha import select
from bhasha.verify import score

base = {json.loads(l)["id"]: json.loads(l) for l in open("results/qwen3.5-4b-base.jsonl", encoding="utf-8")}
extra = {}
for f in sys.argv[1:]:  # optional extra greedy outputs (e.g. dpo2) added as candidates
    for l in open(f, encoding="utf-8"):
        r = json.loads(l); extra.setdefault(r["id"], []).append(r["output"])
out = []
for l in open("data/rollouts/test_samples4.jsonl", encoding="utf-8"):
    r = json.loads(l)
    if r["split"] != "test" or r["id"] not in base:
        continue
    s = r["samples"]; s = ast.literal_eval(s) if isinstance(s, str) else s
    cands = [base[r["id"]]["output"]] + [x["text"] for x in s] + extra.get(r["id"], [])
    pick = select.pick(r["source"], r["lang"], cands)
    b = base[r["id"]]
    out.append({**b, "model": "base-4b+verifier-best-of-%d" % len(cands), "output": pick,
                "score": score(r["source"], pick, r["lang"], reference=r["reference"]).asdict()})
name = os.environ.get("OUT") or "results/bestofn%s.jsonl" % ("-plus" if len(sys.argv) > 1 else "")
with open(name, "w", encoding="utf-8") as f:
    for o in out: f.write(json.dumps(o, ensure_ascii=False) + "\n")
print(name, len(out))
