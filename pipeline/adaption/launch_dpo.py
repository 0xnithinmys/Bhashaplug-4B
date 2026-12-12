"""Step 3c: upload a DPO pairs file to Adaption (raw) and start AutoScientist alignment training (SFT then DPO).

Usage: python -m pipeline.adaption.launch_dpo data/dpo/dpo_round1.jsonl round1 [max_iterations]
Env:   HYPER='{"rpo_alpha": 1.0, "dpo_beta": 0.3}'  hyperparameter overrides (JSON)
       DRY=1  upload + print recommended hyperparameters, do not launch
Writes data/dpo/<name>_dataset_id.txt and data/dpo/<name>_run_id.txt
"""
import json
import sys
import time

from adaption import Adaption
from dotenv import load_dotenv

load_dotenv(".env")
src, name = sys.argv[1], sys.argv[2]
iters = int(sys.argv[3]) if len(sys.argv) > 3 else 3
c = Adaption()

clean = f"data/dpo/{name}_upload.jsonl"
with open(clean, "w", encoding="utf-8") as f:
    for l in open(src, encoding="utf-8"):
        p = json.loads(l)
        f.write(json.dumps({k: p[k] for k in ("prompt", "chosen", "rejected")}, ensure_ascii=False) + "\n")

ds = c.datasets.upload_file(clean, name=f"bhashaplug-dpo-{name}", processing_mode="raw",
                            column_mapping={"prompt": "prompt", "chosen": "chosen", "rejected": "rejected"})
did = getattr(ds, "dataset_id", None) or getattr(ds, "id", None)
open(f"data/dpo/{name}_dataset_id.txt", "w").write(did)
print("dataset", did, flush=True)
for _ in range(90):
    d = c.datasets.get_status(did).model_dump()
    print("status", {k: d.get(k) for k in ("status", "row_count")}, flush=True)
    if d.get("row_count"):
        break
    time.sleep(10)

import os
rec = c.autoscientist.recommend_hyperparams(dataset_id=did, model="Qwen/Qwen3.5-4B").model_dump()
print("recommended:", json.dumps(rec, default=str), flush=True)
if os.environ.get("DRY"):
    sys.exit(0)
hyper = json.loads(os.environ.get("HYPER", "{}"))
kw = {"hyperparams": hyper} if hyper else {}
print("overrides:", hyper, flush=True)
run = c.autoscientist.create(dataset_id=did, model="Qwen/Qwen3.5-4B", training_method="alignment",
                             max_iterations=iters, idempotency_key=f"bhashaplug-dpo-{name}", **kw)
d = run.model_dump()
print("run:", json.dumps({k: d.get(k) for k in ("id", "status", "model", "max_iterations", "training_method")}, default=str))
open(f"data/dpo/{name}_run_id.txt", "w").write(d["id"])
