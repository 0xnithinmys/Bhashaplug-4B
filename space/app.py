"""BhashaPlug demo (Hugging Face Space).

Tabs:
  1. Translate         - live translation if BACKEND_URL (OpenAI-compatible, e.g. vLLM serving BhashaPlug-4B) is set
  2. Benchmark explorer - WebLoc-Bench outputs, base model vs BhashaPlug, with the checker's verdict
  3. Code-safety checker - paste any translation (from ChatGPT, Google, anyone) and see what it broke
"""
import glob
import json
import os
import random
import sys

import gradio as gr

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bhasha.prompt import messages  # noqa: E402
from bhasha.verify import LANGS, protected_tokens, score  # noqa: E402

LANG_CHOICES = [(f"{v[0]} ({k})", k) for k, v in LANGS.items()]

# ---------- results files: results/<model-name>.jsonl, one row per test string ----------
RESULTS = {}
for p in sorted(glob.glob(os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", "*.jsonl"))):
    rows = [json.loads(l) for l in open(p, encoding="utf-8")]
    if rows:
        RESULTS[rows[0].get("model", os.path.basename(p))] = {r["id"] + r["lang"]: r for r in rows}
MODELS = sorted(RESULTS, key=lambda m: (0 if "base" in m.lower() else 2 if "397b" in m.lower() else 1, m))  # base first


def verdict(source, output, lang, reference=None):
    s = score(source, output, lang, reference)
    src, out = protected_tokens(source), protected_tokens(output)
    missing = [t for t in src if src.count(t) > out.count(t)]
    extra = [t for t in out if out.count(t) > src.count(t)]
    lines = [("code intact" if s.markup_exact else "CODE BROKEN"),
             ("brands kept" if s.glossary_ok else "BRAND NAME CHANGED"),
             (f"{LANGS[lang][0]} script" if s.script_ratio >= 0.9 else f"WRONG SCRIPT ({s.script_ratio:.0%} {LANGS[lang][0]})")]
    if s.preamble:
        lines.append("CHATTY PREAMBLE")
    if missing:
        lines.append("missing: " + ", ".join(f"`{t}`" for t in dict.fromkeys(missing)))
    if extra:
        lines.append("invented: " + ", ".join(f"`{t}`" for t in dict.fromkeys(extra)))
    if s.chrf is not None:
        lines.append(f"chrF++ vs human: {s.chrf:.1f}")
    return s, "  \n".join(lines)


# ---------- tab 1: live translation ----------
def translate(text, lang):
    url = os.environ.get("BACKEND_URL")
    if not url:
        return "Live translation is offline in this Space. See the Benchmark explorer tab for real model outputs.", ""
    from openai import OpenAI
    client = OpenAI(base_url=url, api_key=os.environ.get("BACKEND_KEY", "none"))
    r = client.chat.completions.create(model=os.environ.get("MODEL", "bhashaplug"), messages=messages(text, lang),
                                       temperature=0, max_tokens=768,
                                       extra_body={"chat_template_kwargs": {"enable_thinking": False}})
    out = r.choices[0].message.content.strip()
    s, v = verdict(text, out, lang)
    shown = out if s.markup_exact else text
    note = "" if s.markup_exact else "  \nNote: the plug-in would show the English original here, because this translation changed code."
    return shown, v + note


# ---------- tab 2: benchmark explorer ----------
def explore(lang, only_code, only_diff, seed):
    if not MODELS:
        return "No results files found."
    base = RESULTS[MODELS[0]]
    keys = [k for k, r in base.items() if r["lang"] == lang and (not only_code or r["n_markup"] > 0)]
    if only_diff and len(MODELS) > 1:
        keys = [k for k in keys if any(k in RESULTS[m] and RESULTS[m][k]["score"]["markup_exact"] != base[k]["score"]["markup_exact"]
                                       for m in MODELS[1:])] or keys
    random.Random(int(seed)).shuffle(keys)
    blocks = []
    for k in keys[:5]:
        r = base[k]
        md = [f"**English:** `{r['source']}`", f"**Human:** {r['reference']}"]
        for m in MODELS:
            if k in RESULTS[m]:
                o = RESULTS[m][k]
                _, v = verdict(o["source"], o["output"], o["lang"], o["reference"])
                md.append(f"**{m}:** {o['output']}  \n<small>{v.replace(chr(10), ' ')}</small>")
        blocks.append("\n\n".join(md))
    return "\n\n---\n\n".join(blocks) or "No examples for this filter."


def summary_table():
    if not MODELS:
        return ""
    head = "| Model | Code broken | chrF++ | Wrong script | Brand broken |\n|---|---|---|---|---|\n"
    rows = []
    for m in MODELS:
        rs = list(RESULTS[m].values())
        mk = [r for r in rs if r["n_markup"] > 0]
        rows.append(f"| {m} | {100*sum(not r['score']['markup_exact'] for r in mk)/max(len(mk),1):.1f}% | "
                    f"{sum(r['score']['chrf'] or 0 for r in rs)/len(rs):.1f} | "
                    f"{100*sum(r['score']['script_ratio'] < 0.9 for r in rs)/len(rs):.1f}% | "
                    f"{100*sum(not r['score']['glossary_ok'] for r in rs)/len(rs):.1f}% |")
    return head + "\n".join(rows)


# ---------- tab 3: checker ----------
def check(source, output, lang):
    if not source.strip() or not output.strip():
        return "Paste the English source and a translation."
    s, v = verdict(source, output, lang)
    return v + ("" if s.markup_exact else "  \nNote: BhashaPlug's plug-in would refuse this translation and keep the English.")


EX_SRC = 'You have <b>%d items</b> in your <a href="/cart">cart</a>. Pay with UPI or {payment_method}.'

with gr.Blocks(title="BhashaPlug") as demo:
    gr.Markdown("# BhashaPlug\n**Any Indian website, in 8 Indian languages, with one line of code, without breaking anything.**  \n"
                "A 4B open model trained with RL on verifiable rewards (Adaption AutoScientist).")
    if MODELS:
        gr.Markdown("### WebLoc-Bench (1,600 held-out website strings)\n" + summary_table())
    with gr.Tab("Translate"):
        with gr.Row():
            src = gr.Textbox(EX_SRC, label="English website text (HTML and placeholders welcome)", lines=4)
            lang = gr.Dropdown(LANG_CHOICES, value="hi", label="Language")
        btn = gr.Button("Translate", variant="primary")
        out = gr.Textbox(label="Translation", lines=4)
        ver = gr.Markdown()
        btn.click(translate, [src, lang], [out, ver])
    with gr.Tab("Benchmark explorer"):
        with gr.Row():
            el = gr.Dropdown(LANG_CHOICES, value="hi", label="Language")
            ec = gr.Checkbox(True, label="Only strings with code")
            ed = gr.Checkbox(False, label="Only where models disagree on code safety")
            es = gr.Number(0, label="Shuffle seed", precision=0)
        eb = gr.Button("Show examples")
        eo = gr.Markdown()
        eb.click(explore, [el, ec, ed, es], eo)
    with gr.Tab("Code-safety checker"):
        cs = gr.Textbox(EX_SRC, label="English source", lines=3)
        co = gr.Textbox(label="Any translation (paste from ChatGPT, Google Translate, etc.)", lines=3)
        cl = gr.Dropdown(LANG_CHOICES, value="hi", label="Language")
        cb = gr.Button("Check")
        cr = gr.Markdown()
        cb.click(check, [cs, co, cl], cr)

if __name__ == "__main__":
    demo.launch()
