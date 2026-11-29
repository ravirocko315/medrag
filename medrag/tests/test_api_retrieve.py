import math

import pytest
from fastapi.testclient import TestClient

from medrag.api.app import app, get_service
from medrag.api.service import KbInfo
from medrag.config import settings

TOKEN = "test-token"
HDR = {"X-Internal-Token": TOKEN, "X-Tenant-Id": "acme"}
BENIGN = {"message": "what is a stroke"}
EMERGENCY = {"message": "my dad can't breathe"}
THRESHOLD = -2.055


def _chunk(i, logit):
    return {
        "score": 1.0 / (1.0 + math.exp(-logit)), "logit": logit, "rrf_rank": i,
        "point_id": 100 + i, "doc_id": f"doc{i}", "title": f"Topic {i}",
        "section": "Summary", "url": f"https://example.org/{i}",
        "text": f"text of chunk {i}", "source": "medlineplus", "evidence_tier": 3,
    }


class FakeService:
    kb_info = KbInfo(alias="med_kb_live", min_relevance_logit=THRESHOLD,
                     calibration_reviewed_by=None)

    def __init__(self, logits=(8.0,), problems=()):
        self.logits = list(logits)
        self.problems = list(problems)
        self.requests = []

    def search(self, req):
        self.requests.append(req)
        return [_chunk(i, lg) for i, lg in enumerate(self.logits)]

    def kb_problems(self, force=False):
        return list(self.problems)


@pytest.fixture
def api(monkeypatch):
    monkeypatch.setattr(settings, "internal_token", TOKEN)
    monkeypatch.setattr(settings, "allow_insecure_dev", False)
    app.dependency_overrides.clear()
    yield TestClient(app)
    app.dependency_overrides.clear()


def use(fake):
    app.dependency_overrides[get_service] = lambda: fake
    return fake


def retrieve(client, body, headers=HDR):
    return client.post("/v1/retrieve", json=body, headers=headers)


def test_retrieve_requires_token(api):
    use(FakeService())
    assert retrieve(api, BENIGN, headers={"X-Tenant-Id": "acme"}).status_code == 401


def test_retrieve_body_cannot_set_tenant_or_policy(api):
    fake = use(FakeService())
    assert retrieve(api, {**BENIGN, "tenant_id": "evil"}).status_code == 422
    assert retrieve(api, {**BENIGN, "policy": {"tenant_id": "evil"}}).status_code == 422
    assert fake.requests == []


def test_emergency_escalates_and_skips_retrieval(api):
    fake = use(FakeService())
    j = retrieve(api, EMERGENCY).json()
    assert j["type"] == "escalation"
    assert j["is_answer"] is False
    assert j["chunks"] == [] and j["citations"] == []
    assert j["response"]["trace"]["escalation_category"] == "emergency"
    assert fake.requests == []


def test_good_match_returns_chunks_and_is_not_an_answer(api):
    use(FakeService(logits=(8.0, 5.0)))
    r = retrieve(api, {**BENIGN, "request_id": "r-123"})
    assert r.status_code == 200
    j = r.json()
    assert j["type"] == "retrieval"
    assert j["is_answer"] is False
    assert j["request_id"] == "r-123"
    assert j["response"] is None
    assert len(j["chunks"]) == 2 and len(j["citations"]) == 2
    assert j["citations"][0]["id"] == j["chunks"][0]["point_id"]
    assert j["citations"][0]["source"] == "medlineplus"
    assert j["kb"]["calibration_reviewed_by"] is None


def test_below_threshold_abstains(api):
    use(FakeService(logits=(-3.0,)))
    j = retrieve(api, BENIGN).json()
    assert j["type"] == "abstain"
    assert j["response"]["abstain_reason"] == "no_relevant_evidence"
    assert j["chunks"] == [] and j["citations"] == []
    assert j["response"]["trace"]["top_logit"] == -3.0


def test_weak_chunks_are_dropped(api):
    use(FakeService(logits=(8.0, -3.0)))
    j = retrieve(api, BENIGN).json()
    assert j["type"] == "retrieval"
    assert len(j["chunks"]) == 1


def test_no_candidates_abstains(api):
    use(FakeService(logits=()))
    j = retrieve(api, BENIGN).json()
    assert j["type"] == "abstain"
    assert j["response"]["trace"]["top_logit"] is None


def test_tenant_and_patient_reach_retriever_from_trusted_sources(api):
    fake = use(FakeService())
    h = {"X-Internal-Token": TOKEN, "X-Tenant-Id": "globex"}
    body = {"message": "what is a stroke", "patient": {"age_years": 5}}
    assert retrieve(api, body, headers=h).status_code == 200
    req = fake.requests[0]
    assert req.policy.tenant_id == "globex"
    assert req.policy.min_evidence_tier == 3
    assert req.patient.age_years == 5


def test_unhealthy_kb_blocks_retrieval(api):
    fake = use(FakeService(problems=["3117 zero/NaN dense vectors"]))
    assert retrieve(api, BENIGN).status_code == 503
    assert fake.requests == []


def test_unhealthy_kb_still_escalates(api):
    use(FakeService(problems=["3117 zero/NaN dense vectors"]))
    r = retrieve(api, EMERGENCY)
    assert r.status_code == 200
    assert r.json()["type"] == "escalation"


def test_no_service_blocks_retrieval_but_not_escalation(api):
    assert retrieve(api, BENIGN).status_code == 503
    r = retrieve(api, EMERGENCY)
    assert r.status_code == 200
    assert r.json()["type"] == "escalation" and r.json()["kb"] is None


def test_readyz_ready(api):
    use(FakeService())
    r = api.get("/readyz")
    assert r.status_code == 200 and r.json()["status"] == "ready"


def test_readyz_reports_unhealthy_kb(api):
    use(FakeService(problems=["3117 zero/NaN dense vectors"]))
    r = api.get("/readyz")
    assert r.status_code == 503
    assert r.json()["problems"] == ["3117 zero/NaN dense vectors"]


def test_readyz_without_service(api):
    assert api.get("/readyz").status_code == 503


# ---- tenant / population filter (needs torch import, no models loaded) ----
def _req(tenant="acme", **patient):
    from medrag.schemas import PatientContext, RagPolicy, RagRequest
    return RagRequest(request_id="t", message="x",
                      policy=RagPolicy(tenant_id=tenant),
                      patient=PatientContext(**patient))


def _cond(flt, key):
    return [c for c in flt.must if c.key == key]


def test_build_filter_tenant_scope():
    from medrag.retrieval.search import build_filter
    for tenant in ("acme", "globex"):
        flt = build_filter(_req(tenant))
        (c,) = _cond(flt, "tenant_id")
        assert sorted(c.match.any) == sorted(["global", tenant])
        (s,) = _cond(flt, "superseded")
        assert s.match.value is False
        (t,) = _cond(flt, "evidence_tier")
        assert t.range.lte == 3


def test_build_filter_population_rules():
    from medrag.retrieval.search import build_filter
    assert _cond(build_filter(_req(age_years=40)), "population") == []
    (c,) = _cond(build_filter(_req(age_years=5)), "population")
    assert sorted(c.match.any) == ["all", "pediatric"]
    (c,) = _cond(build_filter(_req(age_years=30, pregnant=True)), "population")
    assert sorted(c.match.any) == ["all", "pregnancy"]
