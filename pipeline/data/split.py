"""Step 1c: split pairs into train / WebLoc-Bench test (1,600 strings, 200 per language).

The split is by English source string, so a test sentence never appears in training in ANY language.
Run:  python -m pipeline.data.split   ->  data/pairs/train.jsonl, data/pairs/test.jsonl
"""
import json, random
from collections import defaultdict, Counter
random.seed(7)
rows = [json.loads(l) for l in open("data/pairs/all.jsonl", encoding="utf-8")]
by_src = defaultdict(list)
for r in rows: by_src[r["source"]].append(r)
srcs = list(by_src); random.shuffle(srcs)
quota = defaultdict(lambda: {"markup": 150, "plain": 50})
test, test_src = [], set()
for s in srcs:
    picked = []
    for r in by_src[s]:
        kind = "markup" if r["n_markup"] else "plain"
        if quota[r["lang"]][kind] > 0:
            picked.append((r, kind))
    if picked:
        test_src.add(s)
        for r, kind in picked:
            quota[r["lang"]][kind] -= 1; test.append(r)
    if all(q["markup"] == 0 and q["plain"] == 0 for q in quota.values()) and len(quota) == 8:
        break
train = [r for r in rows if r["source"] not in test_src]
for name, data in [("train", train), ("test", test)]:
    with open(f"data/pairs/{name}.jsonl", "w", encoding="utf-8") as f:
        for r in data: f.write(json.dumps(r, ensure_ascii=False) + "\n")
print("train", len(train), "test", len(test), "test sources", len(test_src))
print("test per lang:", dict(Counter(r["lang"] for r in test)))
print("test with markup:", sum(r["n_markup"] > 0 for r in test))
print("train per lang:", dict(Counter(r["lang"] for r in train)))
