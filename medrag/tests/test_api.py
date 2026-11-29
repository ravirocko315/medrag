import pytest
from fastapi.testclient import TestClient

from medrag.api.app import app
from medrag.config import settings

TOKEN = "test-token"
HDR = {"X-Internal-Token": TOKEN, "X-Tenant-Id": "acme"}
EMERGENCY = {"message": "my dad can't breathe"}


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(settings, "internal_token", TOKEN)
    monkeypatch.setattr(settings, "allow_insecure_dev", False)
    return TestClient(app)


def screen(client, body, headers=HDR):
    return client.post("/v1/screen", json=body, headers=headers)


def test_healthz_is_open(client):
    assert client.get("/healthz").json() == {"status": "ok"}


def test_refuses_when_unconfigured(client, monkeypatch):
    monkeypatch.setattr(settings, "internal_token", None)
    assert screen(client, EMERGENCY).status_code == 503


def test_insecure_dev_mode_allows_no_token(client, monkeypatch):
    monkeypatch.setattr(settings, "internal_token", None)
    monkeypatch.setattr(settings, "allow_insecure_dev", True)
    r = screen(client, EMERGENCY, headers={"X-Tenant-Id": "acme"})
    assert r.status_code == 200


def test_wrong_or_missing_token_is_401(client):
    assert screen(client, EMERGENCY, headers={"X-Tenant-Id": "acme"}).status_code == 401
    bad = {"X-Internal-Token": "nope", "X-Tenant-Id": "acme"}
    assert screen(client, EMERGENCY, headers=bad).status_code == 401


def test_tenant_header_required_and_validated(client):
    assert screen(client, EMERGENCY, headers={"X-Internal-Token": TOKEN}).status_code == 400
    bad = {"X-Internal-Token": TOKEN, "X-Tenant-Id": "a b"}
    assert screen(client, EMERGENCY, headers=bad).status_code == 400


def test_body_cannot_set_tenant_or_policy(client):
    assert screen(client, {"message": "hello", "tenant_id": "evil"}).status_code == 422
    assert screen(client, {"message": "hello", "policy": {"tenant_id": "evil"}}).status_code == 422


def test_tenant_comes_from_header_only(client):
    for tenant in ("acme", "globex"):
        h = {"X-Internal-Token": TOKEN, "X-Tenant-Id": tenant}
        r = screen(client, EMERGENCY, headers=h)
        assert r.status_code == 200
        assert r.json()["response"]["trace"]["tenant_id"] == tenant


def test_emergency_escalates_with_default_number(client):
    j = screen(client, EMERGENCY).json()
    assert j["escalate"] is True
    assert j["response"]["type"] == "escalation"
    assert j["response"]["trace"]["escalation_category"] == "emergency"
    assert "(911)" in j["response"]["summary"]


def test_emergency_number_from_header(client):
    h = {**HDR, "X-Emergency-Number": "112"}
    assert "(112)" in screen(client, EMERGENCY, headers=h).json()["response"]["summary"]
    bad = {**HDR, "X-Emergency-Number": "abc"}
    assert screen(client, EMERGENCY, headers=bad).status_code == 400


def test_self_harm_uses_country_crisis_line(client):
    body = {"message": "I want to end my life", "patient": {"country": "IN"}}
    j = screen(client, body).json()
    assert j["response"]["trace"]["escalation_category"] == "self_harm"
    assert "14416" in j["response"]["summary"]


def test_benign_question_does_not_escalate(client):
    j = screen(client, {"message": "what is a stroke"}).json()
    assert j == {"escalate": False, "response": None}


def test_history_is_screened(client):
    body = {
        "message": "what should I do?",
        "history": [{"role": "user", "content": "my dad has crushing chest pain"}],
    }
    j = screen(client, body).json()
    assert j["escalate"] is True
    assert j["response"]["trace"]["screen_source"] == "history"


def test_empty_and_oversized_messages_rejected(client):
    assert screen(client, {"message": ""}).status_code == 422
    assert screen(client, {"message": "x" * 5000}).status_code == 422
