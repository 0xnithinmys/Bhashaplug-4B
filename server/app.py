"""BhashaPlug translation server.

POST /translate {"lang": "hi", "texts": ["<b>Hello</b> {name}", ...]} -> {"translations": [...]}

- Every sentence is translated once and cached in SQLite, so repeat visits cost nothing.
- Any translation that fails the code-safety check is replaced by the English source.
- The model backend is any OpenAI-compatible endpoint:
    * self-hosted BhashaPlug (vLLM / llama.cpp / Ollama)  BACKEND_URL=http://localhost:8001/v1
    * Adaption hosted models for comparison                 BACKEND=adaption

Run:  uvicorn server.app:app --port 8000
"""
import os
import re
import sqlite3
import threading
from concurrent.futures import ThreadPoolExecutor

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from bhasha.prompt import messages
from bhasha.select import pick
from bhasha.verify import LANGS, score

BACKEND = os.environ.get("BACKEND", "openai")
MODEL = os.environ.get("MODEL", "bhashaplug")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # works from any cwd
DB = os.environ.get("CACHE_DB", os.path.join(ROOT, "server", "cache.sqlite"))
MAX_TEXTS = 200

if BACKEND == "adaption":
    from dotenv import load_dotenv
    from adaption import Adaption

    load_dotenv(os.path.join(ROOT, ".env"))
    _client = Adaption(max_retries=3)
    _chat = _client.chat.completions.create
    _extra = {"reasoning_effort": "none"} if MODEL.startswith("qwen3.5") else None
else:
    from openai import OpenAI

    _client = OpenAI(base_url=os.environ.get("BACKEND_URL", "http://localhost:8001/v1"),
                     api_key=os.environ.get("BACKEND_KEY", "none"))
    _chat = _client.chat.completions.create
    _extra = {"chat_template_kwargs": {"enable_thinking": False}}

_lock = threading.Lock()
_db = sqlite3.connect(DB, check_same_thread=False)
_db.execute("CREATE TABLE IF NOT EXISTS t (lang TEXT, src TEXT, out TEXT, PRIMARY KEY (lang, src))")
_pool = ThreadPoolExecutor(8)

app = FastAPI(title="BhashaPlug")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])


class Req(BaseModel):
    lang: str
    texts: list[str]


N_SAMPLES = int(os.environ.get("N_SAMPLES", "4"))  # extra sampled candidates; 0 = greedy only
MODELS = [MODEL] + [m for m in os.environ.get("EXTRA_MODELS", "").split(",") if m]  # e.g. a LoRA served by vLLM


def _candidates(src: str, lang: str) -> list[str]:
    msgs, outs, err = messages(src, lang), [], None
    for m in MODELS:  # one greedy answer per model
        try:
            r = _chat(model=m, messages=msgs, temperature=0.0, max_tokens=1024, extra_body=_extra)
            outs.append(r.choices[0].message.content or "")
        except Exception as e:  # one model down must not kill the request
            err = e
    if not outs and err:
        raise err
    if N_SAMPLES:
        try:  # vLLM / OpenAI-compatible servers return n samples in one call
            r = _chat(model=MODEL, messages=msgs, temperature=0.8, top_p=0.95, n=N_SAMPLES,
                      max_tokens=1024, extra_body=_extra)
            outs += [c.message.content or "" for c in r.choices]
        except Exception:
            pass  # backend without n>1: greedy candidates only
    return outs


_LETTERS = re.compile(r"[A-Za-z]{2,}")
_TAG = re.compile(r"<[^>]*>|&[#\w]+;|\{[^{}]*\}|%(\d+\$)?[sdf]|https?://\S+")


def _needs_model(src: str) -> bool:
    """Skip strings with no English words outside code: '₹499', '%s', '<br>', '{count}'."""
    return bool(_LETTERS.search(_TAG.sub(" ", src)))


def _translate(src: str, lang: str) -> str:
    if not _needs_model(src):
        return src
    try:
        out = pick(src, lang, _candidates(src, lang))  # checker-guided best-of-N (see bhasha/select.py)
    except Exception as e:  # backend down or timed out: show English, don't cache
        print(f"[bhashaplug] {lang} failed: {e!r}")
        return src
    s = score(src, out, lang)
    return out if (s.markup_exact and not s.preamble and out) else src  # never ship broken code


@app.post("/translate")
def translate(req: Req):
    if req.lang not in LANGS:
        return {"error": f"unsupported language {req.lang}", "translations": req.texts}
    texts = req.texts[:MAX_TEXTS]
    with _lock:
        hits = dict(_db.execute(
            f"SELECT src, out FROM t WHERE lang=? AND src IN ({','.join('?' * len(texts))})",
            [req.lang, *texts]).fetchall()) if texts else {}
    todo = [t for t in dict.fromkeys(texts) if t not in hits]
    for src, out in zip(todo, _pool.map(lambda s: _translate(s, req.lang), todo)):
        hits[src] = out
        if out != src:
            with _lock:
                _db.execute("INSERT OR REPLACE INTO t VALUES (?,?,?)", (req.lang, src, out))
                _db.commit()
    return {"translations": [hits[t] for t in texts] + req.texts[MAX_TEXTS:],  # extras stay English
            "cached": len(texts) - len(todo)}


@app.get("/health")
def health():
    with _lock:
        n = _db.execute("SELECT COUNT(*) FROM t").fetchone()[0]
    return {"ok": True, "model": MODEL, "extra_models": MODELS[1:], "samples": N_SAMPLES,
            "backend": BACKEND, "langs": list(LANGS), "cached_strings": n}


app.mount("/", StaticFiles(directory=os.path.join(ROOT, "demo"), html=True), name="demo")
