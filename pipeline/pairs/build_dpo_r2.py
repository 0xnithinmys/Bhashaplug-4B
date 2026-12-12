"""Step 4, round 2 (the released adapter): DPO pairs: fully on-policy negatives (no synthetic corruptions).

Why: round 1 mixed in synthetic negatives (the human reference with one deliberate flaw). Those pairs were
trivially separable: DPO loss fell to 0.007, pair accuracy hit 1.0 by mid-epoch, and the chosen log-prob went
down (reward/chosen -1.2), the classic sign of DPO learning "avoid the obvious" instead of "write better".

Round 2, for every training string with 4 base-model rollouts:
  rejected = the model's own worst sample (a real mistake the model actually makes)
  chosen   = the model's own best sample if it passes every hard check (code exact, target script, brands kept,
             no preamble) and chrF++ >= SELF_CHRF   -> "self" pair, a close on-policy contrast
             otherwise the best verified translation (Adaptive Data rewrite / human reference) -> "reference" pair
Pairs are kept when reward(chosen) - reward(rejected) >= margin (SELF_MARGIN for self pairs, REF_MARGIN otherwise).

Run:     python -m pipeline.pairs.build_dpo_r2
Output: data/dpo/dpo_round2.jsonl (prompt, chosen, rejected + metadata)
"""
import json
import os
import random
import sys
from collections import Counter

from bhasha.prompt import system_prompt
from bhasha.verify import score

random.seed(7)
SELF_CHRF = float(os.environ.get("SELF_CHRF", "50"))
SELF_MARGIN = float(os.environ.get("SELF_MARGIN", "0.5"))
REF_MARGIN = float(os.environ.get("REF_MARGIN", "1.0"))
ROLLOUTS = os.environ.get("ROLLOUTS", "data/rollouts/rollouts_full.jsonl")
OUT = os.environ.get("OUT", "data/dpo/dpo_round2.jsonl")


def passes(s: dict) -> bool:
    return s["markup_exact"] and s["script_ratio"] >= 0.9 and s["glossary_ok"] and not s["preamble"]


def main() -> None:
    train = {r["id"]: r for r in map(json.loads, open("data/pairs/train.jsonl", encoding="utf-8"))}
    adaptive = {}
    if os.path.exists("data/adaptive/adapted.jsonl"):
        for l in open("data/adaptive/adapted.jsonl", encoding="utf-8"):
            a = json.loads(l)
            e = (a.get("enhanced_completion") or "").strip()
            if e and passes(score(a["input"], e, a["lang"]).asdict()):
                adaptive[(a["lang"], a["input"])] = e

    pairs, kinds, chosen_from, per_lang, skipped = [], Counter(), Counter(), Counter(), Counter()
    for l in open(ROLLOUTS, encoding="utf-8"):
        ro = json.loads(l)
        if ro["split"] != "train" or ro["id"] not in train:
            continue
        r = train[ro["id"]]
        samples = [s for s in ro["samples"] if s["text"].strip()]
        if not samples:
            skipped["empty"] += 1
            continue
        best = max(samples, key=lambda s: s["score"]["reward"])
        worst = min(samples, key=lambda s: s["score"]["reward"])
        wr = worst["score"]["reward"]

        if passes(best["score"]) and (best["score"]["chrf"] or 0) >= SELF_CHRF and best["score"]["reward"] - wr >= SELF_MARGIN:
            chosen, kind, src = best["text"], "self", "self"
        else:
            chosen, src = r["reference"], "reference"
            cs = score(r["source"], r["reference"], r["lang"], r["reference"]).reward
            if (r["lang"], r["source"]) in adaptive:
                chosen, src = adaptive[(r["lang"], r["source"])], "adaptive"
            if not passes(score(r["source"], chosen, r["lang"]).asdict()):
                skipped["reference_fails_checks"] += 1
                continue
            if cs - wr < REF_MARGIN:
                skipped["gap_too_small"] += 1
                continue
            kind = "reference"
        if chosen.strip() == worst["text"].strip():
            skipped["identical"] += 1
            continue
        kinds[kind] += 1
        chosen_from[src] += 1
        per_lang[r["lang"]] += 1
        pairs.append({"prompt": system_prompt(r["lang"]) + "\n\nText:\n" + r["source"],
                      "chosen": chosen, "rejected": worst["text"], "lang": r["lang"], "kind": kind,
                      "chosen_from": src, "rejected_reward": wr, "rejected_fails_hard": not passes(worst["score"]),
                      "id": r["id"]})
    random.shuffle(pairs)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w", encoding="utf-8") as f:
        for p in pairs:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")
    print(f"{len(pairs)} pairs -> {OUT}")
    print("kind:", dict(kinds), "chosen from:", dict(chosen_from))
    print("per language:", dict(sorted(per_lang.items())))
    print("rejected breaks a hard check:", sum(p["rejected_fails_hard"] for p in pairs))
    print("skipped:", dict(skipped))


if __name__ == "__main__":
    sys.exit(main())
