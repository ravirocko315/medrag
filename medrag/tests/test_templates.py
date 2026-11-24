from medrag.schemas import RagRequest, RagPolicy, PatientContext
from medrag.nlp.templates import escalation


def _req(num="911", country=None):
    return RagRequest(request_id="1", message="x", policy=RagPolicy(emergency_number=num),
                      patient=PatientContext(country=country))


def test_emergency_uses_policy_number():
    r = escalation("emergency", _req("112"), {})
    assert r.type == "escalation" and "112" in r.summary and r.citations == []


def test_self_harm_us_line():
    r = escalation("self_harm", _req(country="US"), {}, rule="self_harm.direct")
    assert "988" in r.summary and r.trace["escalation_rule"] == "self_harm.direct"


def test_self_harm_unknown_country_falls_back():
    assert "findahelpline.com" in escalation("self_harm", _req(country="ZZ"), {}).summary
