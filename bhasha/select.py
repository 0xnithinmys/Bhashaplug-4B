"""Verifier-guided best-of-N: pick one translation from several candidates without any reference.

Rank by the checker's reference-free reward (code exact, brand terms kept, target script, no preamble);
break ties by MBR consensus (average chrF++ against the other candidates). Used by the server and by
pipeline/evaluate/eval_bestofn.py, so the benchmark measures exactly what ships.
"""
from sacrebleu.metrics import CHRF

from bhasha.verify import score

_CHRF = CHRF(word_order=2)


def pick(source: str, lang: str, candidates: list[str]) -> str:
    cands = [c.strip() for c in candidates if c and c.strip()]
    if not cands:
        return ""

    def key(i: int):
        c = cands[i]
        others = [o for j, o in enumerate(cands) if j != i]
        mbr = sum(_CHRF.sentence_score(c, [o]).score for o in others) / max(1, len(others))
        return (score(source, c, lang).reward, mbr)

    return cands[max(range(len(cands)), key=key)]
