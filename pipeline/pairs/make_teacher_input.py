"""Step 4a (round 4): the training strings for the 397B teacher, i.e. every train row that has rollouts.

Run:  python -m pipeline.pairs.make_teacher_input
then: python -m pipeline.evaluate.eval_hosted qwen3.5-397b --in data/teacher/teacher_in_r4.jsonl --out data/teacher/teacher.jsonl --workers 12
"""
import json
import os

KEEP = ("id", "project", "lang", "source", "reference", "n_markup", "split")

if __name__ == "__main__":
    os.makedirs("data/teacher", exist_ok=True)
    n = 0
    with open("data/teacher/teacher_in_r4.jsonl", "w", encoding="utf-8") as f:
        for line in open("data/rollouts/rollouts_full.jsonl", encoding="utf-8"):
            r = json.loads(line)
            if r["split"] == "train":
                f.write(json.dumps({k: r[k] for k in KEEP}, ensure_ascii=False) + "\n")
                n += 1
    print(n, "rows -> data/teacher/teacher_in_r4.jsonl")
