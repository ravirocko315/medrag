from typing import Protocol


class LLMError(RuntimeError):
    """Any failure talking to a model: network, timeout, bad status."""


class LLMClient(Protocol):
    name: str
    model: str

    def chat(self, system: str, user: str, *, json_schema: dict | None = None,
             temperature: float = 0.0, max_tokens: int = 512) -> str: ...
