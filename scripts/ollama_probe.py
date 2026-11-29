"""Why does the analyzer fall back?  python -m scripts.ollama_probe"""
import os
import time

import httpx

from medrag.nlp.analyzer import SYSTEM, SCHEMA, analyze
from medrag.llm.ollama import OllamaClient

URL = os.environ.get("MEDRAG_OLLAMA_URL", "http://localhost:11434")
MODEL = os.environ.get("MEDRAG_LLM_MODEL", "qwen2.5:7b")
USER = "<message>\nmy child has a fever and a rash\n</message>"

try:
    tags = httpx.get(f"{URL}/api/tags", timeout=10)
    print("GET /api/tags ->", tags.status_code,
          [m["name"] for m in tags.json().get("models", [])])
    print("version:", httpx.get(f"{URL}/api/version", timeout=10).text)
except Exception as e:
    print("cannot reach ollama:", repr(e))
    raise SystemExit(1)


def call(label, fmt):
    payload = {"model": MODEL, "stream": False,
               "messages": [{"role": "system", "content": SYSTEM},
                            {"role": "user", "content": USER}],
               "options": {"temperature": 0.0, "num_ctx": 4096,
                           "num_predict": 300, "seed": 0}}
    if fmt is not None:
        payload["format"] = fmt
    t = time.time()
    try:
        r = httpx.post(f"{URL}/api/chat", json=payload, timeout=180)
    except Exception as e:
        print(f"\n[{label}] EXCEPTION {e!r}")
        return
    print(f"\n[{label}] HTTP {r.status_code} in {time.time() - t:.1f}s")
    try:
        print(repr(r.json()["message"]["content"][:700]))
    except Exception:
        print(r.text[:500])


call("schema format", SCHEMA)
call("plain json format", "json")
call("no format", None)

print("\n--- analyze() with the real client ---")
a = analyze(OllamaClient(), "my child has a fever and a rash")
print("source:", a.source, "| note:", a.note)
print("queries:", a.search_queries)
