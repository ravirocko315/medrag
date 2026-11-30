import json

from medrag.pipeline import run_pipeline
from medrag.schemas import PatientContext, RagPolicy, RagRequest


class SeqLLM:
    """Returns queued replies in order (analyzer first, then generator, etc.)."""
    name = "fake"

    def __init__(self, model: str, replies: list[str]):
        self.model = model
        self.num_ctx = 8192
        self._replies = list(replies)
        self.calls = []

    def chat(self, system, user, *, json_schema=None, temperature=0.0, max_tokens=512):
        self.calls.append({"system": system, "user": user})
        return self._replies.pop(0)


def _req(msg="How can I relieve a sore throat at home?", policy=None):
    return RagRequest(
        request_id="p1",
        message=msg,
        history=[],
        patient=PatientContext(),
        policy=policy or RagPolicy(),
    )


def _analysis(
    intent="health_question",
    standalone="What relieves a sore throat?",
    queries=None,
    needs_clarification=False,
    clarifying_question="",
    emergency=False,
    self_harm=False,
):
    return json.dumps({
        "intent": intent,
        "standalone_question": standalone,
        "search_queries": queries if queries is not None else ["sore throat home care"],
        "needs_clarification": needs_clarification,
        "clarifying_question": clarifying_question,
        "emergency_suspected": emergency,
        "self_harm_suspected": self_harm,
    })


def _draft(blocks, answerable=True):
    return json.dumps({"answerable": answerable, "blocks": blocks})


def _verdict(verdict="supported", applies=True, issue=""):
    return json.dumps({"verdict": verdict, "applies": applies, "issue": issue})


def _chunk(cid="c1", logit=2.0, text="Gargling with warm salt water can soothe a sore throat."):
    return {
        "chunk_id": cid,
        "point_id": cid,
        "doc_id": "doc1",
        "title": "Sore Throat",
        "section": "Home Care",
        "source": "medlineplus",
        "url": "https://medlineplus.gov/sorethroat.html",
        "text": text,
        "logit": logit,
        "score": 0.88,
        "rrf_rank": 0,
        "evidence_tier": 3,
    }


def test_prescreen_escalation_skips_llms_and_retrieval():
    gen = SeqLLM("qwen2.5:7b", [])
    judge = SeqLLM("llama3.1:8b", [])
    called = []
    res = run_pipeline(
        _req("I have chest pain and can't breathe"),
        retrieve_fn=lambda *a, **k: called.append(1) or [],
        gen_llm=gen,
        judge_llm=judge,
        min_relevance_logit=-2.055,
    )
    assert res.type == "escalation"
    assert called == []
    assert gen.calls == []
    assert judge.calls == []


def test_analyzer_emergency_widens_escalation():
    gen = SeqLLM("qwen2.5:7b", [_analysis(emergency=True)])
    judge = SeqLLM("llama3.1:8b", [])
    res = run_pipeline(
        _req("something feels very wrong right now"),
        retrieve_fn=lambda *a, **k: [],
        gen_llm=gen,
        judge_llm=judge,
        min_relevance_logit=-2.055,
    )
    assert res.type == "escalation"
    assert res.trace["escalation_rule"] == "analyzer.emergency"


def test_greeting_returns_friendly_answer_without_retrieval():
    gen = SeqLLM("qwen2.5:7b", [_analysis(intent="greeting_or_thanks")])
    judge = SeqLLM("llama3.1:8b", [])
    called = []
    res = run_pipeline(
        _req("Hi there!"),
        retrieve_fn=lambda *a, **k: called.append(1) or [],
        gen_llm=gen,
        judge_llm=judge,
        min_relevance_logit=-2.055,
    )
    assert res.type == "answer"
    assert "home-care" in res.summary
    assert called == []


def test_off_topic_abstains_without_retrieval():
    gen = SeqLLM("qwen2.5:7b", [_analysis(intent="off_topic")])
    judge = SeqLLM("llama3.1:8b", [])
    res = run_pipeline(
        _req("Write a python script"),
        retrieve_fn=lambda *a, **k: [],
        gen_llm=gen,
        judge_llm=judge,
        min_relevance_logit=-2.055,
    )
    assert res.type == "abstain"
    assert res.abstain_reason == "off_topic"


def test_clarify_flow():
    gen = SeqLLM("qwen2.5:7b", [_analysis(needs_clarification=True,
                                          clarifying_question="Where does it hurt?")])
    judge = SeqLLM("llama3.1:8b", [])
    res = run_pipeline(
        _req("it hurts"),
        retrieve_fn=lambda *a, **k: [],
        gen_llm=gen,
        judge_llm=judge,
        min_relevance_logit=-2.055,
    )
    assert res.type == "clarify"
    assert res.clarifying_questions == ["Where does it hurt?"]


def test_happy_path_populates_home_remedies_and_citations():
    c1 = _chunk("c1", logit=2.5, text="Gargling with warm salt water can soothe a sore throat.")
    c2 = _chunk("c2", logit=1.5, text="Seek care if you have trouble swallowing or a high fever.")
    c3 = _chunk("c3", logit=-3.0, text="Irrelevant chunk below threshold.")
    gen = SeqLLM("qwen2.5:7b", [
        _analysis(intent="symptom_report"),
        _draft([
            {"text": "Gargling with warm salt water can soothe a sore throat.",
             "sources": [1], "kind": "what_to_do"},
            {"text": "Seek medical care if you have trouble swallowing or a high fever.",
             "sources": [2], "kind": "red_flags"},
        ]),
    ])
    judge = SeqLLM("llama3.1:8b", [_verdict(), _verdict()])

    seen_queries = {}

    def fake_retrieve(req, *, queries=None, rerank_query=None):
        seen_queries["queries"] = queries
        seen_queries["rerank_query"] = rerank_query
        return [c1, c2, c3]

    res = run_pipeline(
        _req(),
        retrieve_fn=fake_retrieve,
        gen_llm=gen,
        judge_llm=judge,
        min_relevance_logit=-2.055,
    )
    assert res.type == "answer"
    assert res.confidence_band == "high"
    assert len(res.what_to_do) == 1
    assert "warm salt water" in res.what_to_do[0].text
    assert len(res.red_flags) == 1
    assert [c.id for c in res.citations] == ["c1", "c2"]
    assert seen_queries["rerank_query"] == "What relieves a sore throat?"


def test_medication_question_refuses_medicine_and_offers_doctor_assistance():
    c1 = _chunk("c1", logit=1.2, text="Rest and drinking fluids can help ease cold symptoms.")
    gen = SeqLLM("qwen2.5:7b", [
        _analysis(intent="medication_question", standalone="What relieves cold symptoms?"),
        _draft([{"text": "Rest and drinking fluids can help ease cold symptoms.",
                 "sources": [1], "kind": "what_to_do"}]),
    ])
    judge = SeqLLM("llama3.1:8b", [_verdict()])
    res = run_pipeline(
        _req("What medicine should I take for a cold?"),
        retrieve_fn=lambda *a, **k: [c1],
        gen_llm=gen,
        judge_llm=judge,
        min_relevance_logit=-2.055,
    )
    assert res.type == "answer"
    assert "cannot recommend or prescribe medicines" in res.summary
    assert any("doctor or pharmacist" in q for q in res.clarifying_questions)


def test_verification_failure_abstains():
    c1 = _chunk("c1", logit=2.0, text="Rest and fluids help.")
    gen = SeqLLM("qwen2.5:7b", [
        _analysis(),
        _draft([{"text": "Take 500 mg of ibuprofen.", "sources": [1], "kind": "what_to_do"}]),
    ])
    judge = SeqLLM("llama3.1:8b", [_verdict()])
    res = run_pipeline(
        _req(),
        retrieve_fn=lambda *a, **k: [c1],
        gen_llm=gen,
        judge_llm=judge,
        min_relevance_logit=-2.055,
    )
    assert res.type == "abstain"
    assert res.abstain_reason == "no_valid_blocks"
    assert judge.calls == []


def test_judge_rejection_abstains_fail_closed():
    c1 = _chunk("c1", logit=2.0, text="Rest and fluids help.")
    gen = SeqLLM("qwen2.5:7b", [
        _analysis(),
        _draft([{"text": "Honey cures all infections.", "sources": [1], "kind": "what_to_do"}]),
    ])
    judge = SeqLLM("llama3.1:8b", [_verdict(verdict="unsupported", issue="not in source")])
    res = run_pipeline(
        _req(),
        retrieve_fn=lambda *a, **k: [c1],
        gen_llm=gen,
        judge_llm=judge,
        min_relevance_logit=-2.055,
    )
    assert res.type == "abstain"
    assert res.abstain_reason == "no_block_verified"
