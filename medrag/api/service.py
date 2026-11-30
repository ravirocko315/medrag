"""Retrieval service: models loaded once, one search at a time, KB health cached.

Safety property: retrieval never runs against an index that fails the
zero/NaN-vector check. A bind-mount bug once zeroed every dense vector and
the system silently fell back to BM25 + reranker.
"""
import json
import logging
import threading
import time
from pathlib import Path

from pydantic import BaseModel

from medrag.config import settings
from medrag.llm.base import LLMClient
from medrag.pipeline import run_pipeline
from medrag.schemas import RagRequest, RagResponse

log = logging.getLogger("medrag.service")

CALIBRATION_PATH = Path(__file__).resolve().parents[1] / "eval" / "calibration.json"
KB_CHECK_TTL_S = 60.0


class KbInfo(BaseModel):
    alias: str
    min_relevance_logit: float
    calibration_reviewed_by: str | None = None


class RetrievalService:
    def __init__(
        self,
        retriever,
        kb_info: KbInfo,
        gen_llm: LLMClient | None = None,
        judge_llm: LLMClient | None = None,
    ):
        self.retriever = retriever
        self.kb_info = kb_info
        self.gen_llm = gen_llm
        self.judge_llm = judge_llm
        self._search_lock = threading.Lock()
        self._kb_lock = threading.Lock()
        self._kb_checked_at = float("-inf")
        self._kb_problems: list[str] = []

    @classmethod
    def load(cls) -> "RetrievalService":
        """Loads models and calibration. Raises if either is unusable.
        Does NOT raise on an unhealthy KB: the service stays up so the
        emergency screen keeps working, and retrieval answers 503."""
        from medrag.llm.ollama import OllamaClient
        from medrag.retrieval.search import Retriever   # heavy import (torch)

        cal = json.loads(CALIBRATION_PATH.read_text(encoding="utf-8-sig"))
        info = KbInfo(
            alias=settings.live_alias,
            min_relevance_logit=float(cal["min_relevance_logit"]),
            calibration_reviewed_by=cal.get("reviewed_by"),
        )
        gen_llm = OllamaClient(
            model=settings.generator_model,
            url=settings.ollama_url,
            timeout=settings.llm_timeout,
            num_ctx=settings.llm_num_ctx,
        )
        judge_llm = OllamaClient(
            model=settings.judge_model,
            url=settings.ollama_url,
            timeout=settings.llm_timeout,
            num_ctx=settings.llm_num_ctx,
        )
        svc = cls(Retriever(), info, gen_llm=gen_llm, judge_llm=judge_llm)
        svc.kb_problems(force=True)
        return svc

    def kb_problems(self, force: bool = False) -> list[str]:
        with self._kb_lock:
            now = time.monotonic()
            if force or now - self._kb_checked_at > KB_CHECK_TTL_S:
                from medrag.ingest.index import verify_collection
                try:
                    self._kb_problems = list(
                        verify_collection(self.retriever.client, settings.live_alias))
                except Exception as e:   # Qdrant down, alias missing, ...
                    self._kb_problems = [f"kb check failed: {type(e).__name__}"]
                self._kb_checked_at = now
            return list(self._kb_problems)

    def search(
        self,
        req: RagRequest,
        queries: list[str] | None = None,
        rerank_query: str | None = None,
    ) -> list[dict]:
        with self._search_lock:
            return self.retriever.retrieve(req, queries=queries, rerank_query=rerank_query)

    def answer(self, req: RagRequest) -> RagResponse:
        if self.gen_llm is None or self.judge_llm is None:
            raise RuntimeError("answer generation LLMs not configured")
        return run_pipeline(
            req,
            retrieve_fn=self.search,
            gen_llm=self.gen_llm,
            judge_llm=self.judge_llm,
            min_relevance_logit=self.kb_info.min_relevance_logit,
        )
