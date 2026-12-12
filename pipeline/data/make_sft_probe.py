"""Step 3a (optional): small SFT probe set, 2,000 verified human translations (250 per language, 70% with code).

Run:  python -m pipeline.data.make_sft_probe   ->  data/sft/sft_probe.jsonl
"""
import json, random
from collections import defaultdict
from bhasha.prompt import system_prompt
random.seed(5)
by = defaultdict(lambda: {"m": [], "p": []})
for l in open("data/pairs/train.jsonl", encoding="utf-8"):
    r = json.loads(l); by[r["lang"]]["m" if r["n_markup"] else "p"].append(r)
rows = []
for lang, d in by.items():
    random.shuffle(d["m"]); random.shuffle(d["p"])
    for r in d["m"][:175] + d["p"][:75]:
        rows.append({"prompt": system_prompt(lang) + "\n\nText:\n" + r["source"], "completion": r["reference"], "lang": lang})
random.shuffle(rows)
import os; os.makedirs("data/sft", exist_ok=True)
with open("data/sft/sft_probe.jsonl", "w", encoding="utf-8") as f:
    for r in rows: f.write(json.dumps(r, ensure_ascii=False) + "\n")
print(len(rows), "rows")
