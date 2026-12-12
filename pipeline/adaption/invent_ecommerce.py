"""Step 3d: synthetic Indian e-commerce strings with Adaption Invent (1,600 rows).

The human data is mostly WordPress admin text. This adds short, code-heavy strings from Indian e-commerce, payments,
delivery and government-service sites (UPI, GST, OTP, rupee prices) across the 8 languages. Like Adaptive Data
output, a row is only used for training if it passes every hard check of bhasha/verify.py.
Run:  DRY=1 python -m pipeline.adaption.invent_ecommerce   (free estimate)
      python -m pipeline.adaption.invent_ecommerce
      LANG_NAME=Tamil ROWS=170 python -m pipeline.adaption.invent_ecommerce   (one language only; a mixed run
      came out mostly Hindi, so per-language runs keep the languages balanced)
"""
import json
import os

from adaption import Adaption
from dotenv import load_dotenv

ROWS = int(os.environ.get("ROWS", "1600"))
PROMPT = ("Short UI strings from Indian e-commerce, payments, food delivery and government-service websites "
          "(buttons, cart and checkout messages, order status, OTP/SMS notices, GST invoices, error messages, help text). "
          "Most strings contain website code that must be copied exactly: HTML tags like <b>, <a href=...>, <strong>, "
          "placeholders like %s, %d, %1$s, {name}, {order_id}, {amount}, URLs and HTML entities. Brand names such as UPI, "
          "Paytm, Razorpay, GST, OTP stay in English. Each row: the English string as the prompt and its natural translation "
          "into one of Hindi, Marathi, Bengali, Gujarati, Tamil, Telugu, Kannada or Malayalam (balanced across the 8) as the "
          "completion, in native script, with every tag and placeholder unchanged.")

LANG_NAME = os.environ.get("LANG_NAME", "")
if LANG_NAME:
    PROMPT = PROMPT.replace("into one of Hindi, Marathi, Bengali, Gujarati, Tamil, Telugu, Kannada or Malayalam (balanced "
                            "across the 8) as the completion", f"into {LANG_NAME} as the completion (every row in {LANG_NAME}, "
                            f"written only in {LANG_NAME} script)")
    assert LANG_NAME in PROMPT

if __name__ == "__main__":
    load_dotenv(".env")
    tag = "bhashaplug-invent-ecommerce" + (f"-{LANG_NAME.lower()}" if LANG_NAME else "")
    r = Adaption().datasets.invent(name=tag, rows=ROWS, dataset_prompt=PROMPT,
                                   estimate=bool(os.environ.get("DRY")), idempotency_key=tag)
    print(json.dumps(r.model_dump(), default=str)[:800])
