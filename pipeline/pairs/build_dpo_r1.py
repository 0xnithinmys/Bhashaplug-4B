"""Step 4, round 1 (historical; collapsed, see README): build DPO preference pairs (prompt, chosen, rejected) for AutoScientist.

chosen   = best verified translation available: Adaptive Data rewrite (only if it passes every hard check),
           else the 397B teacher (if it keeps code exact and scores higher), else the human reference
rejected = the base model's own worst rollout (on-policy RL negative) when Kaggle rollouts exist,
           otherwise a synthetic negative that reproduces a typical small-model failure.

Only pairs where reward(chosen) - reward(rejected) >= MARGIN are kept.
Output: data/dpo/dpo_pairs.jsonl  with columns prompt, chosen, rejected (+ metadata)
"""
import json
import os
import random
import re
import sys

from bhasha.prompt import system_prompt
from bhasha.verify import DEFAULT_GLOSSARY, protected_tokens, score

random.seed(3)
MARGIN = 1.0
TARGET = int(os.environ.get("TARGET", "14000"))

TRANSLIT = {"WordPress": {"hi": "वर्डप्रेस", "mr": "वर्डप्रेस", "bn": "ওয়ার্ডপ্রেস", "ta": "வேர்ட்பிரஸ்", "te": "వర్డ్‌ప్రెస్",
                          "kn": "ವರ್ಡ್‌ಪ್ರೆಸ್", "gu": "વર્ડપ્રેસ", "ml": "വേർഡ്പ്രസ്സ്"},
            "WooCommerce": {"hi": "वूकॉमर्स", "mr": "वूकॉमर्स", "bn": "উকমার্স", "ta": "வூகாமர்ஸ்", "te": "వూకామర్స్",
                            "kn": "ವೂಕಾಮರ್ಸ್", "gu": "વૂકોમર્સ", "ml": "വൂകൊമേഴ്സ്"}}
PH_WORDS = {"hi": "नाम", "mr": "नाव", "bn": "নাম", "ta": "பெயர்", "te": "పేరు", "kn": "ಹೆಸರು", "gu": "નામ", "ml": "പേര്"}


def corrupt(src: str, ref: str, lang: str) -> str | None:
    """Return a plausible wrong translation, or None if no failure mode applies."""
    toks = protected_tokens(ref)
    modes = []
    if toks:
        modes += ["drop_tag", "mangle_placeholder", "space_in_token", "translate_attr"]
    if any(t in ref for t in TRANSLIT):
        modes.append("translit_brand")
    modes += ["preamble", "leftover_english"]
    random.shuffle(modes)
    for m in modes:
        out = ref
        if m == "drop_tag":
            tags = [t for t in toks if t.startswith("<")]
            if not tags:
                continue
            out = ref.replace(random.choice(tags), "", 1)
        elif m == "mangle_placeholder":
            ph = [t for t in toks if t.startswith(("{", "%", "$"))]
            if not ph:
                continue
            t = random.choice(ph)
            out = ref.replace(t, "{" + PH_WORDS[lang] + "}" if t.startswith("{") else t.replace("%", "% ", 1), 1)
        elif m == "space_in_token":
            t = random.choice(toks)
            if len(t) < 3:
                continue
            out = ref.replace(t, t[:1] + " " + t[1:], 1)
        elif m == "translate_attr":
            hrefs = re.findall(r'href="([^"]+)"', ref)
            if not hrefs:
                continue
            out = ref.replace(hrefs[0], hrefs[0].rstrip("/") + "-" + lang, 1)
        elif m == "translit_brand":
            b = next(t for t in TRANSLIT if t in ref)
            out = ref.replace(b, TRANSLIT[b][lang])
        elif m == "preamble":
            out = "Here is the translation:\n" + ref
        elif m == "leftover_english":
            words = [w for w in re.findall(r"[A-Za-z]{4,}", src) if w not in DEFAULT_GLOSSARY]
            if not words:
                continue
            out = ref + " (" + " ".join(words[:3]) + ")"
        if out != ref:
            return out
    return None


def main() -> None:
    train = {r["id"]: r for r in map(json.loads, open("data/pairs/train.jsonl", encoding="utf-8"))}
    rollouts = {}
    if os.path.exists("data/rollouts/rollouts.jsonl"):
        for l in open("data/rollouts/rollouts.jsonl", encoding="utf-8"):
            r = json.loads(l)
            if r["split"] == "train":
                rollouts[r["id"]] = r["samples"]
    teacher = {}
    if os.path.exists("data/teacher/teacher.jsonl"):
        for l in open("data/teacher/teacher.jsonl", encoding="utf-8"):
            r = json.loads(l)
            teacher[r["id"]] = r["output"]

    # Adaptive Data (Adaption) rewrites: used only when our checker verifies them
    adaptive = {}
    if os.path.exists("data/adaptive/adapted.jsonl"):
        for l in open("data/adaptive/adapted.jsonl", encoding="utf-8"):
            a = json.loads(l)
            e = (a.get("enhanced_completion") or "").strip()
            if not e:
                continue
            s_ = score(a["input"], e, a["lang"])
            if s_.markup_exact and s_.script_ratio >= 0.9 and s_.glossary_ok and not s_.preamble:
                adaptive[(a["lang"], a["input"])] = e
    print("verified adaptive rewrites:", len(adaptive))

    # Equal pairs per language. Within a language: on-policy pairs first, then synthetic negatives.
    langs = sorted({r["lang"] for r in train.values()})
    quota = TARGET // len(langs)
    per_lang = {l: 0 for l in langs}
    pairs, kinds = [], {"on_policy": 0, "synthetic": 0}
    src_count = {"reference": 0, "teacher": 0, "adaptive": 0}
    adaptive_ids = [i for i, r in train.items() if (r["lang"], r["source"]) in adaptive and i not in rollouts]
    seen = set(rollouts) | set(adaptive_ids)
    ids = list(rollouts) + adaptive_ids + [i for i in train if i not in seen]
    for rid in ids:
        r = train[rid]
        if per_lang[r["lang"]] >= quota:
            continue
        ref_s = score(r["source"], r["reference"], r["lang"], r["reference"])
        chosen, cs, src = r["reference"], ref_s.reward, "reference"
        if rid in teacher:
            ts = score(r["source"], teacher[rid], r["lang"], r["reference"])
            if ts.markup_exact and ts.reward > cs:
                chosen, cs, src = teacher[rid], ts.reward, "teacher"
        if (r["lang"], r["source"]) in adaptive:
            chosen = adaptive[(r["lang"], r["source"])]
            # a verified rewrite of the reference: chrF vs that same reference under-rates it, so keep the reference's bar
            cs, src = max(cs, score(r["source"], chosen, r["lang"], r["reference"]).reward), "adaptive"
        rejected, kind = None, None
        if rid in rollouts:
            worst = min(rollouts[rid], key=lambda s: s["score"]["reward"])
            if cs - worst["score"]["reward"] >= MARGIN and worst["text"].strip():
                rejected, kind = worst["text"], "on_policy"
        if rejected is None:
            bad = corrupt(r["source"], r["reference"], r["lang"])
            if bad and cs - score(r["source"], bad, r["lang"], r["reference"]).reward >= MARGIN:
                rejected, kind = bad, "synthetic"
        if rejected is None or rejected.strip() == chosen.strip():
            continue
        kinds[kind] += 1
        src_count[src] += 1
        per_lang[r["lang"]] += 1
        pairs.append({"prompt": system_prompt(r["lang"]) + "\n\nText:\n" + r["source"],
                      "chosen": chosen, "rejected": rejected, "lang": r["lang"], "kind": kind,
                      "chosen_from": src, "id": rid})
        if len(pairs) >= quota * len(langs):
            break
    random.shuffle(pairs)
    print("per language:", per_lang)
    os.makedirs("data/dpo", exist_ok=True)
    with open(os.environ.get("OUT", "data/dpo/dpo_pairs.jsonl"), "w", encoding="utf-8") as f:
        for p in pairs:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")
    print(f"{len(pairs)} pairs", kinds, "chosen from:", src_count)


if __name__ == "__main__":
    sys.exit(main())
