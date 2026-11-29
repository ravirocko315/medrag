import json

from medrag.llm.base import LLMError
from medrag.nlp.analyzer import analyze, parse_analysis
from medrag.schemas import PatientContext

GOOD = {
    "intent": "symptom_report",
    "standalone_question": "What can cause a fever and rash in a child?",
    "search_queries": ["measles", "chickenpox"],
    "needs_clarification": False,
    "clarifying_question": "",
    "emergency_suspected": False,
    "self_harm_suspected": False,
}


class Fake:
    name = "fake"
    model = "fake"

    def __init__(self, out=None, exc=None):
        self.out, self.exc, self.last_user = out, exc, None

    def chat(self, system, user, **kw):
        self.last_user = user
        if self.exc:
            raise self.exc
        return self.out


def test_valid_json_is_parsed():
    a = analyze(Fake(json.dumps(GOOD)), "my child has a fever and a rash")
    assert a.source == "llm"
    assert a.search_queries == ["measles", "chickenpox"]
    assert a.clarifying_question is None


def test_garbage_falls_back_with_safe_defaults():
    a = analyze(Fake("sorry I cannot help"), "hello there")
    assert a.source == "fallback"
    assert a.standalone_question == "hello there"
    assert not a.emergency_suspected and not a.self_harm_suspected


def test_llm_error_falls_back():
    a = analyze(Fake(exc=LLMError("down")), "what is asthma")
    assert a.source == "fallback" and a.standalone_question == "what is asthma"


def test_unknown_intent_falls_back():
    bad = dict(GOOD, intent="make_a_diagnosis")
    assert analyze(Fake(json.dumps(bad)), "x").source == "fallback"


def test_search_queries_cleaned_and_truncated():
    d = dict(GOOD, search_queries=["a", " ", "b", "c", "d", "e"])
    assert parse_analysis(json.dumps(d), "m").search_queries == ["a", "b", "c"]


def test_oversized_rewrite_replaced_by_original():
    d = dict(GOOD, standalone_question="x" * 1000)
    assert parse_analysis(json.dumps(d), "orig question").standalone_question == "orig question"


def test_clarify_without_question_is_dropped():
    d = dict(GOOD, needs_clarification=True, clarifying_question="")
    assert parse_analysis(json.dumps(d), "m").needs_clarification is False


def test_json_inside_code_fence():
    raw = "```json\n" + json.dumps(GOOD) + "\n```"
    assert parse_analysis(raw, "m").source == "llm"


def test_patient_context_reaches_prompt():
    f = Fake(json.dumps(GOOD))
    analyze(f, "fever and rash", patient=PatientContext(age_years=4))
    assert "age 4 years" in f.last_user


def test_fallback_records_reason():
    a = analyze(Fake("sorry I cannot help"), "hello there")
    assert a.source == "fallback" and a.note and "ValueError" in a.note
    b = analyze(Fake(exc=LLMError("down")), "hello there")
    assert b.note and "down" in b.note
