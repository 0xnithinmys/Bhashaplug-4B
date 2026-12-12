"""Step 3b, round 4: Adaptive Data on the training strings not adapted yet.

Uploads every round-4 training string that has no Adaptive Data rewrite, gets a free estimate, and launches
the same Adaptive Data recipe as before only if the estimate is at most MAX_CREDITS.
Run:  python -m pipeline.adaption.adaptive_data_r4      (DRY=1: upload + estimate only)
Writes data/adaptive/r4_dataset_id.txt (input dataset) and prints the run response.
"""
import json
import os
import sys
import time

from adaption import Adaption
from dotenv import load_dotenv

from bhasha.verify import LANGS

MAX_CREDITS = float(os.environ.get("MAX_CREDITS", "200"))
BLUEPRINT = ("You are a website localization engine for Indian businesses. Copy every HTML tag, attribute, "
             "placeholder (%s, %1$s, {name}), URL, email and HTML entity exactly. Keep brand names (WordPress, "
             "WooCommerce, UPI, Paytm, Razorpay, GST) in English. Write natural, polite target-language text in the "
             "native script, using Indian conventions for currency (₹). Output only the translation.")
ARGS = dict(column_mapping={"prompt": "instruction", "context": ["input"], "completion": "output"},
            brand_controls={"blueprint": BLUEPRINT, "length": "concise", "hallucination_mitigation": True},
            recipe_specification={"recipes": {"deduplication": True}})

done = {(a["lang"], a["input"]) for a in map(json.loads, open("data/adaptive/adapted.jsonl", encoding="utf-8"))}
rows = [r for r in map(json.loads, open("data/teacher/teacher_in_r4.jsonl", encoding="utf-8"))
        if (r["lang"], r["source"]) not in done]
inp = "data/adaptive/r4_in.jsonl"
with open(inp, "w", encoding="utf-8") as f:
    for r in rows:
        f.write(json.dumps({"instruction": f"Translate this website text from English to {LANGS[r['lang']][0]}, keeping all "
                                           "HTML tags, placeholders, URLs and brand names exactly.",
                            "input": r["source"], "output": r["reference"], "lang": r["lang"]}, ensure_ascii=False) + "\n")
print("rows", len(rows), flush=True)

load_dotenv(".env")
c = Adaption()
idf = "data/adaptive/r4_dataset_id.txt"
if os.path.exists(idf):
    did = open(idf).read().strip()
else:
    ds = c.datasets.upload_file(inp, name="bhashaplug-adaptive-r4")
    did = getattr(ds, "dataset_id", None) or ds.id
    open(idf, "w").write(did)
print("dataset", did, flush=True)
for _ in range(90):
    d = c.datasets.get_status(did).model_dump()
    if d.get("row_count"):
        break
    time.sleep(10)
print("status", d.get("status"), d.get("row_count"), flush=True)

est = c.datasets.adapt(did, estimate=True, **ARGS).model_dump()
print("estimate:", json.dumps({k: v for k, v in est.items() if "credit" in k or "cost" in k}, default=str), flush=True)
cost = next((v for k, v in est.items() if "estimated" in k and isinstance(v, (int, float))), None)
if cost is None or cost > MAX_CREDITS:
    print(f"not launching: estimate {cost} > {MAX_CREDITS} (or unknown)")
    sys.exit(1)
if os.environ.get("DRY"):
    sys.exit(0)
run = c.datasets.adapt(did, **ARGS).model_dump()
print("launched:", json.dumps(run, default=str)[:800])
