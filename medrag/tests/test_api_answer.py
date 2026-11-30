import json
import math

import pytest
from fastapi.testclient import TestClient

from medrag.api.app import app, get_service
from medrag.api.service import KbInfo, RetrievalService
from medrag.config import settings

TOKEN = "test-token"
HDR = {"X-Internal-Token": TOKEN, "X-Tenant-Id": "acme"}
THRESHOLD = -2.055


class FakeLLM:
    name = "fake"

    def __init__(self, model: str, replies: list[str]):
        self.model = model
        self.num_ctx = 8192
        self._replies = list(replies)

    def chat(self, system, user, *, json_schema=None, temperature=0.0, max_tokens=512):
        return self._replies.pop(0)


class FakeRetriever:
    def __init__(self, logits=(2.0,)):
        self.logits = list(logits)

    def retrieve(self, req, queries=None, rerank_query=None):
        return [{
            "score": 1.0 / (1.0 + math.exp(-lg)),
            "logit": lg,
            "rrf_rank": i,
            "point_id": 100 + i,
            "doc_id": f"doc{i}",
            "title": "Sore Throat",
            "section": "Home Care",
            "url": "https://medlineplus.gov/sorethroat.html",
            "text": "Warm salt water gargles can soothe a sore throat.",
            "source": "medlineplus",
            "evidence_tier": 3,
        } for i, lg in enumerate(self.logits)]


def _make_service(logits=(2.0,), problems=(), gen=None, judge=None):
    info = KbInfo(alias="med_kb_live", min_relevance_logit=THRESHOLD)
    svc = RetrievalService(FakeRetriever(logits), info, gen_llm=gen, judge_llm=judge)
    svc._kb_problems = list(problems)
    svc._kb_checked_at = float("inf")
    return svc


@pytest.fixture
def api(monkeypatch):
    monkeypatch.setattr(settings, "internal_token", TOKEN)
    monkeypatch.setattr(settings, "allow_insecure_dev", False)
    app.dependency_overrides.clear()
    yield TestClient(app)
    app.dependency_overrides.clear()


def test_answer_requires_auth_and_tenant(api):
    assert api.post("/v1/answer", json={"message": "hello"}).status_code == 401
    assert api.post("/v1/answer", json={"message": "hello"},
                    headers={"X-Internal-Token": TOKEN}).status_code == 400


def test_answer_escalation_works_even_when_kb_unhealthy(api):
    svc = _make_service(problems=["0 vectors"])
    app.dependency_overrides[get_service] = lambda: svc
    r = api.post("/v1/answer", json={"message": "my dad can't breathe"}, headers=HDR)
    assert r.status_code == 200
    assert r.json()["type"] == "escalation"


def test_answer_returns_503_when_kb_unhealthy(api):
    svc = _make_service(problems=["0 vectors"])
    app.dependency_overrides[get_service] = lambda: svc
    r = api.post("/v1/answer", json={"message": "what helps a sore throat"}, headers=HDR)
    assert r.status_code == 503


def test_answer_happy_path(api):
    analysis = json.dumps({
        "intent": "health_question",
        "standalone_question": "What helps a sore throat?",
        "search_queries": ["sore throat relief"],
        "needs_clarification": False,
        "clarifying_question": "",
        "emergency_suspected": False,
        "self_harm_suspected": False,
    })
    draft = json.dumps({
        "answerable": True,
        "blocks": [{"text": "Warm salt water gargles can soothe a sore throat.",
                    "sources": [1], "kind": "what_to_do"}],
    })
    verdict = json.dumps({"verdict": "supported", "applies": True, "issue": ""})
    svc = _make_service(
        gen=FakeLLM("qwen2.5:7b", [analysis, draft]),
        judge=FakeLLM("llama3.1:8b", [verdict]),
    )
    app.dependency_overrides[get_service] = lambda: svc

    r = api.post("/v1/answer", json={"message": "what helps a sore throat"}, headers=HDR)
    assert r.status_code == 200
    data = r.json()
    assert data["type"] == "answer"
    assert len(data["what_to_do"]) == 1
    assert "salt water" in data["what_to_do"][0]["text"]
    assert len(data["citations"]) == 1
    assert data["confidence_band"] == "high"


def test_answer_rejects_invalid_policy_headers(api):
    svc = _make_service()
    app.dependency_overrides[get_service] = lambda: svc
    r1 = api.post("/v1/answer", json={"message": "hello"},
                  headers={**HDR, "X-Allow-Dosing": "maybe"})
    assert r1.status_code == 400
    r2 = api.post("/v1/answer", json={"message": "hello"},
                  headers={**HDR, "X-Min-Evidence-Tier": "9"})
    assert r2.status_code == 400
