"""BhashaPlug verifier: the reward function for RL and the metric for evaluation.

Every check is deterministic: no human and no LLM judge. Given an English source
string and a candidate translation, it reports whether the website "code" survived
(HTML tags, printf/brace placeholders, URLs, entities), whether the output is in the
right script, whether protected brand terms were kept, and, when a human reference
is available, the chrF++ similarity to it.
"""
from __future__ import annotations

import re
import unicodedata
from collections import Counter
from dataclasses import dataclass, asdict

from sacrebleu.metrics import CHRF

LANGS = {
    "hi": ("Hindi", "DEVANAGARI"),
    "mr": ("Marathi", "DEVANAGARI"),
    "bn": ("Bengali", "BENGALI"),
    "ta": ("Tamil", "TAMIL"),
    "te": ("Telugu", "TELUGU"),
    "kn": ("Kannada", "KANNADA"),
    "gu": ("Gujarati", "GUJARATI"),
    "ml": ("Malayalam", "MALAYALAM"),
}

# Things a website translator must copy byte-for-byte.
_PROTECTED = re.compile(
    r"""
    <!--.*?-->                                  # HTML comments
  | </?[a-zA-Z][a-zA-Z0-9-]*(?:\s[^<>]*?)?/?>    # HTML tags with their attributes
  | %(?:\d+\$)?[-+ 0#]*\d*(?:\.\d+)?[sdifuxXeEgGc%]   # printf: %s %d %1$s %%
  | \{\{\s*[\w.$-]+\s*\}\}                       # {{ mustache }}
  | \$\{[^}]+\}                                  # ${template}
  | \{\s*\$?[\w.-]+\s*\}                         # {placeholder} / { $fluent }
  | \[[a-z_]+[^\]]*\]                            # [shortcode attr="x"]
  | https?://[^\s<>"']+                          # URLs
  | [\w.+-]+@[\w-]+\.[\w.-]+                     # emails
  | &(?:[a-zA-Z]+|\#\d+|\#x[0-9a-fA-F]+);        # HTML entities
    """,
    re.VERBOSE | re.DOTALL,
)

# Brand / product terms that must not be translated or transliterated when present.
DEFAULT_GLOSSARY = [
    "WordPress", "WooCommerce", "PayPal", "Stripe", "Google", "Gutenberg", "Jetpack",
    "Akismet", "PHP", "MySQL", "HTML", "CSS", "JavaScript", "REST API", "URL", "SKU",
    "UPI", "Razorpay", "Paytm", "GST", "PIN", "OTP", "SMS", "Gravatar", "RSS",
]

_CHRF = CHRF(word_order=2)  # chrF++


def protected_tokens(text: str) -> list[str]:
    return [m.group(0) for m in _PROTECTED.finditer(text)]


def _strip_protected(text: str) -> str:
    return _PROTECTED.sub(" ", text)


def _script_of(ch: str) -> str | None:
    if not ch.isalpha():
        return None
    try:
        name = unicodedata.name(ch)
    except ValueError:
        return None
    return name.split(" ")[0]  # e.g. DEVANAGARI, LATIN, TAMIL


def script_ratio(text: str, lang: str, glossary: list[str]) -> float:
    """Share of letters (outside code and brand terms) written in the target script."""
    want = LANGS[lang][1]
    body = _strip_protected(text)
    for term in glossary:
        body = body.replace(term, " ")
    scripts = [s for s in (_script_of(c) for c in body) if s]
    if not scripts:
        return 1.0
    return sum(s == want for s in scripts) / len(scripts)


@dataclass
class Score:
    markup_exact: bool      # every protected token preserved, same multiset
    markup_recall: float    # share of source tokens present in output
    markup_extra: int       # tokens in output that were not in source (hallucinated code)
    script_ratio: float     # 0..1, target-script share of letters
    glossary_ok: bool       # every brand term in source appears verbatim in output
    chrf: float | None      # chrF++ vs human reference (0..100), None if no reference
    preamble: bool          # model chatted ("Here is the translation") instead of translating
    reward: float           # scalar used for RL pair selection

    def asdict(self) -> dict:
        return asdict(self)


_PREAMBLE = re.compile(r"^\s*(here(?:'s| is)|sure|translation\s*:|हिंदी|in \w+:)", re.I)


def score(source: str, output: str, lang: str, reference: str | None = None,
          glossary: list[str] | None = None) -> Score:
    glossary = DEFAULT_GLOSSARY if glossary is None else glossary
    src_tok = Counter(protected_tokens(source))
    out_tok = Counter(protected_tokens(output))
    common = sum((src_tok & out_tok).values())
    total = sum(src_tok.values())
    recall = 1.0 if total == 0 else common / total
    extra = sum((out_tok - src_tok).values())
    exact = recall == 1.0 and extra == 0

    terms = [t for t in glossary if re.search(rf"(?<!\w){re.escape(t)}(?!\w)", _strip_protected(source))]
    gloss_ok = all(t in output for t in terms)

    sr = script_ratio(output, lang, terms)
    chrf = _CHRF.sentence_score(output, [reference]).score if reference else None
    pre = bool(_PREAMBLE.match(output)) and not _PREAMBLE.match(source)

    # Reward: hard gates for code safety, then quality.
    r = 0.0
    r += 2.0 if exact else (recall - 0.5 * extra) - 1.0
    r += 0.5 if gloss_ok else -0.5
    r += min(sr, 0.95) / 0.95 - 0.5                 # >=95% target script gets full credit
    r += (chrf / 100.0) * 2.0 if chrf is not None else 0.0
    r -= 1.0 if pre else 0.0
    if not output.strip():
        r = -5.0
    return Score(exact, round(recall, 4), extra, round(sr, 4), gloss_ok,
                 None if chrf is None else round(chrf, 2), pre, round(r, 4))


if __name__ == "__main__":
    src = 'Hello {name}, your order <a href="/orders/%1$s">#%1$s</a> of %2$s is confirmed on WooCommerce.'
    good = 'नमस्ते {name}, आपका ऑर्डर <a href="/orders/%1$s">#%1$s</a> जिसकी राशि %2$s है, WooCommerce पर पुष्टि हो गया है।'
    bad = 'नमस्ते {नाम}, आपका ऑर्डर <a href="/आदेश/%1$s">#%1$s</a> %2$s का वूकॉमर्स पर पुष्टि है।'
    for name, out in [("good", good), ("bad", bad)]:
        print(name, score(src, out, "hi", reference=good).asdict())
