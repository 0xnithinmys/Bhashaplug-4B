"""Summarize a results file (one JSON row per test string with the model output and Score)."""
import json
import sys
from collections import defaultdict


def summarize(path: str) -> dict:
    rows = [json.loads(l) for l in open(path, encoding="utf-8")]
    groups = defaultdict(list)
    for r in rows:
        groups["ALL"].append(r)
        groups[r["lang"]].append(r)
    out = {}
    for g, rs in groups.items():
        mk = [r for r in rs if r["n_markup"] > 0]
        chrf = [r["score"]["chrf"] for r in rs if r["score"]["chrf"] is not None]
        out[g] = {
            "n": len(rs),
            "code_broken_%": round(100 * sum(not r["score"]["markup_exact"] for r in mk) / max(len(mk), 1), 1),
            "chrF++": round(sum(chrf) / max(len(chrf), 1), 1),
            "wrong_script_%": round(100 * sum(r["score"]["script_ratio"] < 0.9 for r in rs) / len(rs), 1),
            "brand_broken_%": round(100 * sum(not r["score"]["glossary_ok"] for r in rs) / len(rs), 1),
            "reward": round(sum(r["score"]["reward"] for r in rs) / len(rs), 3),
        }
    return out


def print_table(path: str) -> None:
    s = summarize(path)
    keys = ["n", "code_broken_%", "chrF++", "wrong_script_%", "brand_broken_%", "reward"]
    print(f"{path}\n{'group':6} " + " ".join(f"{k:>15}" for k in keys))
    for g in ["ALL"] + sorted(k for k in s if k != "ALL"):
        print(f"{g:6} " + " ".join(f"{s[g][k]:>15}" for k in keys))


if __name__ == "__main__":
    for p in sys.argv[1:]:
        print_table(p)
