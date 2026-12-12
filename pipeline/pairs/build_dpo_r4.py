"""Step 4, round 4: DPO pairs: on-policy negatives, chosen distilled from the best verified fluent translation.

Lessons from rounds 1-3:
  round 1  synthetic negatives -> trivially easy pairs -> collapse
  round 2  on-policy negatives, chosen mostly the human reference -> learned the rules, lost fluency (chrF 39)
  round 3  same pairs, gentler -> over-learned the script reward
Round 4 keeps round 2's on-policy rejected side, but picks chosen from more fluent sources:
  candidates = the model's own best sample, the 397B teacher, Adaptive Data rewrites (old + round 4)
  each must pass every hard check (code exact, target script, brands kept, no preamble);
  chosen = the candidate with the highest chrF++ against the human reference;
  fallback = the human reference itself (if it passes the checks).
  rejected = the model's own worst sample.
Pairs are kept when reward(chosen) - reward(rejected) >= MARGIN (rewards computed with the same reference).
MARGIN 0.35 is the largest value that gives Adaption's 12,000-pair minimum (0.5 gives 11,178).

Needs: data/teacher/teacher.jsonl (make_teacher_input + eval_hosted qwen3.5-397b), data/adaptive/adapted_r4.jsonl
Run:     python -m pipeline.pairs.build_dpo_r4
Output: data/dpo/dpo_round4.jsonl
"""
import json
import os
import random
import sys
from collections import Counter

from bhasha.prompt import system_prompt
from bhasha.verify import score

random.seed(11)
MARGIN = float(os.environ.get("MARGIN", "0.35"))
OUT = os.environ.get("OUT", "data/dpo/dpo_round4.jsonl")
ADAPTIVE = ["data/adaptive/adapted.jsonl", "data/adaptive/adapted_r4.jsonl"]


def passes(s) -> bool:
    return s.markup_exact and s.script_ratio >= 0.9 and s.glossary_ok and not s.preamble


def main() -> None:
    train = {r["id"]: r for r in map(json.loads, open("data/pairs/train.jsonl", encoding="utf-8"))}
    teacher = {}
    for l in open("data/teacher/teacher.jsonl", encoding="utf-8"):
        t = json.loads(l)
        if t.get("output"):
            teacher[t["id"]] = t["output"]
    adaptive = {}
    for p in ADAPTIVE:
        if os.path.exists(p):
            for l in open(p, encoding="utf-8"):
                a = json.loads(l)
                e = (a.get("enhanced_completion") or "").strip()
                if e:
                    adaptive[(a["lang"], a["input"])] = e
    print(f"teacher outputs: {len(teacher)}  adaptive rewrites: {len(adaptive)}")

    pairs, src_count, per_lang, skipped = [], Counter(), Counter(), Counter()
    for l in open("data/rollouts/rollouts_full.jsonl", encoding="utf-8"):
        ro = json.loads(l)
        if ro["split"] != "train" or ro["id"] not in train:
            continue
        r = train[ro["id"]]
        src, ref, lang = r["source"], r["reference"], r["lang"]
        samples = [s for s in ro["samples"] if s["text"].strip()]
        if not samples:
            skipped["no_samples"] += 1
            continue
        worst = min(samples, key=lambda s: s["score"]["reward"])
        best_self = max(samples, key=lambda s: s["score"]["reward"])["text"]

        cands = [("self", best_self)]
        if r["id"] in teacher:
            cands.append(("teacher", teacher[r["id"]]))
        if (lang, src) in adaptive:
            cands.append(("adaptive", adaptive[(lang, src)]))
        scored = [(name, text, score(src, text, lang, ref)) for name, text in cands if text.strip()]
        ok = [c for c in scored if passes(c[2]) and c[1].strip() != worst["text"].strip()]
        if ok:
            name, chosen, cs = max(ok, key=lambda c: c[2].chrf or 0)
        else:
            cs = score(src, ref, lang, ref)
            if not passes(cs):
                skipped["nothing_passes"] += 1
                continue
            name, chosen = "reference", ref
        wr = score(src, worst["text"], lang, ref)
        if cs.reward - wr.reward < MARGIN:
            skipped["gap_too_small"] += 1
            continue
        src_count[name] += 1
        per_lang[lang] += 1
        pairs.append({"prompt": system_prompt(lang) + "\n\nText:\n" + src, "chosen": chosen, "rejected": worst["text"],
                      "lang": lang, "chosen_from": name, "chosen_chrf": cs.chrf, "rejected_reward": wr.reward,
                      "rejected_fails_hard": not passes(wr), "id": r["id"]})
    random.shuffle(pairs)
    with open(OUT, "w", encoding="utf-8") as f:
        for p in pairs:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")
    print(f"{len(pairs)} pairs -> {OUT}")
    print("chosen from:", dict(src_count))
    print("per language:", dict(sorted(per_lang.items())))
    print("mean chosen chrF:", round(sum(p["chosen_chrf"] or 0 for p in pairs) / max(len(pairs), 1), 1))
    print("rejected breaks a hard check:", sum(p["rejected_fails_hard"] for p in pairs))
    print("skipped:", dict(skipped))


if __name__ == "__main__":
    sys.exit(main())
