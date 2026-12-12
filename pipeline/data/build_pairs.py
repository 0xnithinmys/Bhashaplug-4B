"""Step 1b: parse WordPress / WooCommerce .po exports into English->Indic pairs with human references.

Run:     python -m pipeline.data.build_pairs   (after download_po)
Output: data/pairs/all.jsonl, one row per (source, lang):
  {"id", "project", "lang", "source", "reference", "n_markup"}
"""
import glob
import hashlib
import json
import os
import re
from collections import Counter, defaultdict

import polib

from bhasha.verify import LANGS, protected_tokens, score

RAW = "data/raw/wp"
OUT = "data/pairs/all.jsonl"


def clean(s: str) -> str:
    return s.replace("\r\n", "\n").strip()


def main() -> None:
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    seen = set()
    rows = []
    stats = defaultdict(Counter)
    for path in sorted(glob.glob(f"{RAW}/*.po")):
        project, lang = os.path.basename(path)[:-3].rsplit("-", 1)
        if lang not in LANGS:
            continue
        for e in polib.pofile(path):
            if e.obsolete or "fuzzy" in e.flags:
                continue
            src = clean(e.msgid)
            ref = clean(e.msgstr or (e.msgstr_plural or {}).get(0, ""))
            if not src or not ref or len(src) < 3 or len(src) > 600:
                continue
            if not re.search(r"[A-Za-z]{2}", src):
                continue
            key = (src, lang)
            if key in seen:
                continue
            seen.add(key)
            # Drop references whose own markup disagrees with the source (translator error):
            # they would teach the model to break code.
            s = score(src, ref, lang)
            n_markup = len(protected_tokens(src))
            stats[lang]["total"] += 1
            if n_markup and not s.markup_exact:
                stats[lang]["dropped_bad_markup"] += 1
                continue
            if s.script_ratio < 0.5:
                stats[lang]["dropped_wrong_script"] += 1
                continue
            stats[lang]["kept"] += 1
            stats[lang]["kept_with_markup"] += int(n_markup > 0)
            rid = hashlib.sha1(f"{lang}|{src}".encode()).hexdigest()[:12]
            rows.append({"id": rid, "project": project, "lang": lang, "source": src,
                         "reference": ref, "n_markup": n_markup})
    with open(OUT, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"wrote {len(rows)} rows -> {OUT}")
    for lang, c in sorted(stats.items()):
        print(lang, dict(c))


if __name__ == "__main__":
    main()
