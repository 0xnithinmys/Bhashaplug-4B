"""Step 3a (optional): upload the 2,000-row SFT probe set to Adaption and print recommended hyperparameters.

Run:  python -m pipeline.adaption.launch_sft_probe   (after pipeline.data.make_sft_probe)
"""
import json
import time

from adaption import Adaption
from dotenv import load_dotenv

if __name__ == "__main__":
    load_dotenv(".env")
    c = Adaption()
    ds = c.datasets.upload_file("data/sft/sft_probe.jsonl", name="bhashaplug-sft-probe", processing_mode="raw",
                                column_mapping={"prompt": "prompt", "completion": "completion"})
    did = getattr(ds, "dataset_id", None) or getattr(ds, "id", None)
    print("dataset", did)
    for _ in range(60):
        d = c.datasets.get_status(did).model_dump()
        print("status", {k: d.get(k) for k in ("status", "row_count")})
        if d.get("row_count"):
            break
        time.sleep(10)
    hp = c.autoscientist.recommend_hyperparams(did, model="Qwen/Qwen3.5-4B")
    print("hyperparams", json.dumps(hp.model_dump(), default=str)[:1500])
