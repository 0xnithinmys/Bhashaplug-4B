"""Step 3b: Adaptive Data on code-heavy reference translations (round 1: 4,793 rows).

Rewrites the human references with Adaption's Adaptive Data (blueprint + hallucination mitigation + dedup).
Only rewrites that still pass every hard check of bhasha/verify.py are used later (pipeline/pairs/).
Run:  python -m pipeline.adaption.adaptive_data DATASET_ID   (an uploaded instruction/input/output dataset)
"""
import json
import sys

from adaption import Adaption
from dotenv import load_dotenv

BLUEPRINT = ("You are a website localization engine for Indian businesses. Copy every HTML tag, attribute, "
             "placeholder (%s, %1$s, {name}), URL, email and HTML entity exactly. Keep brand names (WordPress, "
             "WooCommerce, UPI, Paytm, Razorpay, GST) in English. Write natural, polite target-language text in the "
             "native script, using Indian conventions for currency (₹). Output only the translation.")

if __name__ == "__main__":
    load_dotenv(".env")
    run = Adaption().datasets.adapt(
        sys.argv[1], column_mapping={"prompt": "instruction", "context": ["input"], "completion": "output"},
        brand_controls={"blueprint": BLUEPRINT, "length": "concise", "hallucination_mitigation": True},
        recipe_specification={"recipes": {"deduplication": True}})
    print(json.dumps(run.model_dump(), indent=1, default=str)[:800])
