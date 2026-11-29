import os

import httpx

from medrag.llm.base import LLMError


class OllamaClient:
    """Local Ollama backend. Swap for the platform gateway later; same .chat() signature."""
    name = "ollama"

    def __init__(self, model: str | None = None, url: str | None = None,
                 timeout: float = 180.0, num_ctx: int = 4096):
        self.model = model or os.environ.get("MEDRAG_LLM_MODEL", "qwen2.5:7b")
        self.url = (url or os.environ.get("MEDRAG_OLLAMA_URL", "http://localhost:11434")).rstrip("/")
        self.timeout = timeout
        self.num_ctx = num_ctx

    def _post(self, payload: dict) -> httpx.Response:
        try:
            return httpx.post(f"{self.url}/api/chat", json=payload, timeout=self.timeout)
        except httpx.HTTPError as e:
            raise LLMError(f"ollama unreachable: {e}") from e

    def chat(self, system: str, user: str, *, json_schema: dict | None = None,
             temperature: float = 0.0, max_tokens: int = 512) -> str:
        payload = {
            "model": self.model,
            "stream": False,
            "messages": [{"role": "system", "content": system},
                         {"role": "user", "content": user}],
            "options": {"temperature": temperature, "num_ctx": self.num_ctx,
                        "num_predict": max_tokens, "seed": 0},
        }
        if json_schema:
            payload["format"] = json_schema
        r = self._post(payload)
        if r.status_code == 400 and json_schema:      # older Ollama: no schema support
            payload["format"] = "json"
            r = self._post(payload)
        if r.status_code != 200:
            raise LLMError(f"ollama HTTP {r.status_code}: {r.text[:200]}")
        try:
            return r.json()["message"]["content"]
        except (KeyError, ValueError) as e:
            raise LLMError(f"unexpected ollama response: {r.text[:200]}") from e
