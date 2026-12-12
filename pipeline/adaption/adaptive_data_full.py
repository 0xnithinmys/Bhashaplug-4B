"""Step 3b (full corpus): Adaptive Data on every training string not adapted yet.

Same recipe as adaptive_data.py / adaptive_data_r4.py, applied to the rest of data/pairs/train.jsonl (test rows are
never sent). Gets a free estimate first and launches only if it is at most MAX_CREDITS.
Run:  PART=0 python -m pipeline.adaption.adaptive_data_full   then PART=1 (each part is half the rows;
      Adaption allows 50,000 rows per launch). DRY=1: upload + estimate only.
"""
import json
import os
import sys
import time

from adaption import Adaption
from dotenv import load_dotenv

from bhasha.verify import LANGS
from pipeline.adaption.adaptive_data import BLUEPRINT

MAX_CREDITS = float(os.environ.get("MAX_CREDITS", "450"))
ARGS = dict(column_mapping={"prompt": "instruction", "context": ["input"], "completion": "output"},
            brand_controls={"blueprint": BLUEPRINT, "length": "concise", "hallucination_mitigation": True},
            recipe_specification={"recipes": {"deduplication": True}})

done = {(a["lang"], a["input"]) for p in ("data/adaptive/adapted.jsonl", "data/adaptive/r4_in.jsonl")
        for a in map(json.loads, open(p, encoding="utf-8"))}
rows = [r for r in map(json.loads, open("data/pairs/train.jsonl", encoding="utf-8")) if (r["lang"], r["source"]) not in done]
PART = int(os.environ.get("PART", "0"))  # Adaption allows 50,000 rows per launch, so the corpus goes in 2 parts
rows = rows[PART::2]
inp = f"data/adaptive/full{PART}_in.jsonl"
with open(inp, "w", encoding="utf-8") as f:
    for r in rows:
        f.write(json.dumps({"instruction": f"Translate this website text from English to {LANGS[r['lang']][0]}, keeping all "
                                           "HTML tags, placeholders, URLs and brand names exactly.",
                            "input": r["source"], "output": r["reference"], "lang": r["lang"]}, ensure_ascii=False) + "\n")
print("part", PART, "rows", len(rows), flush=True)

load_dotenv(".env")
c = Adaption()
idf = f"data/adaptive/full{PART}_dataset_id.txt"
if os.path.exists(idf):
    did = open(idf).read().strip()
else:
    ds = c.datasets.upload_file(inp, name=f"bhashaplug-adaptive-full-{PART}")
    did = getattr(ds, "dataset_id", None) or ds.id
    open(idf, "w").write(did)
print("dataset", did, flush=True)
for _ in range(180):
    d = c.datasets.get_status(did).model_dump()
    if d.get("row_count"):
        break
    time.sleep(10)
print("status", d.get("status"), d.get("row_count"), flush=True)

est = c.datasets.adapt(did, estimate=True, **ARGS).model_dump()
cost = est.get("estimated_credits_consumed")
print("estimate:", cost, "credits,", est.get("estimated_minutes"), "min", flush=True)
if cost is None or cost > MAX_CREDITS:
    sys.exit(f"not launching: estimate {cost} > {MAX_CREDITS} (or unknown)")
if os.environ.get("DRY"):
    sys.exit(0)
run = c.datasets.adapt(did, **ARGS).model_dump()
print("launched:", json.dumps({k: run.get(k) for k in ("run_id", "dataset_id", "estimated_minutes", "estimated_credits_consumed")}))
