"""Step 2a: pick the prompts the base model translates in rollout_gpu.py.
- all 1,600 WebLoc-Bench test rows (1 greedy sample each -> base-model baseline)
- ~16k training rows (4 samples each -> RL rollouts), markup-heavy, balanced across languages."""
import json, random
from collections import defaultdict
random.seed(11)
train = [json.loads(l) for l in open("data/pairs/train.jsonl", encoding="utf-8")]
test = [json.loads(l) for l in open("data/pairs/test.jsonl", encoding="utf-8")]
by_lang = defaultdict(lambda: {"m": [], "p": []})
for r in train:
    by_lang[r["lang"]]["m" if r["n_markup"] else "p"].append(r)
pick = []
for lang, d in by_lang.items():
    random.shuffle(d["m"]); random.shuffle(d["p"])
    m = d["m"][:1500]                       # up to 1,500 with code per language
    p = d["p"][:2000 - len(m)]              # top up to 2,000 per language
    pick += [{**r, "split": "train"} for r in m + p]
pick += [{**r, "split": "test"} for r in test]
import os; os.makedirs("data/rollouts", exist_ok=True)
with open("data/rollouts/rollout_prompts.jsonl", "w", encoding="utf-8") as f:
    for r in pick: f.write(json.dumps(r, ensure_ascii=False) + "\n")
print("train prompts", sum(r["split"]=="train" for r in pick), "test", len(test),
      "with code", sum(r["n_markup"]>0 for r in pick))
