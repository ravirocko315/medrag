"""End-to-end MedRAG pipeline: prescreen -> analyze -> retrieve -> generate -> verify.

Fail-closed by design:
  - Prescreen escalations override everything.
  - Analyzer emergency/self-harm flags only widen (OR) escalations.
  - Only verified, source-cited blocks ever reach the user.
  - Never recommends or prescribes medicines when allow_label_dosing_text is False.
"""
from collections.abc import Callable

from medrag.gen.generator import DraftBlock, generate
from medrag.llm.base import LLMClient
from medrag.nlp.analyzer import Analysis, analyze
from medrag.nlp.safety import prescreen
from medrag.nlp.templates import escalation
from medrag.schemas import AnswerBlock, Citation, RagRequest, RagResponse
from medrag.verify.verifier import verify

_DISCLAIMER = (
    "This is general health information for educational purposes, not a diagnosis or medical "
    "advice. If your symptoms worsen or don't improve, please consult a doctor."
)
_MEDICATION_NOTE = (
    "I cannot recommend or prescribe medicines or dosages. Please consult a doctor or "
    "pharmacist for medication advice—let me know if you need further assistance."
)
_GREETING_REPLY = (
    "Hello! I can share general health information and safe home-care tips from trusted "
    "medical sources. I don't diagnose conditions or prescribe medicines. How can I help today?"
)
_OFF_TOPIC_REPLY = (
    "I can only help with general health and medical information questions. "
    "Please ask a health-related question if you'd like information."
)
_ABSTAIN_REPLY = (
    "I don't have enough verified medical source information to answer that safely. "
    "Please consult a doctor or healthcare professional for personalized guidance."
)


def _cid(c: dict) -> str:
    return str(c.get("chunk_id") or c.get("point_id") or "")


def _s(x) -> str | None:
    return None if x is None else str(x)


def _citation(c: dict) -> Citation:
    return Citation(
        id=_cid(c),
        title=str(c.get("title") or "Unknown"),
        source=_s(c.get("source")) or "unknown",
        url=_s(c.get("url")),
        pub_date=_s(c.get("pub_date")),
        version=_s(c.get("version")),
        section=_s(c.get("section")),
        evidence_tier=int(c.get("evidence_tier", 99)),
    )


def _dedup_queries(analysis: Analysis, fallback_msg: str) -> list[str]:
    raw = [analysis.standalone_question, *analysis.search_queries]
    seen, out = set(), []
    for q in raw:
        q = (q or "").strip()
        if q and q.lower() not in seen:
            seen.add(q.lower())
            out.append(q)
    return out or [fallback_msg]


def _confidence_band(top_logit: float | None) -> str:
    if top_logit is None:
        return "low"
    if top_logit >= 1.0:
        return "high"
    if top_logit >= -1.0:
        return "moderate"
    return "low"


def _abstain(reason: str, trace: dict, *, summary: str = _ABSTAIN_REPLY,
             questions: list[str] | None = None) -> RagResponse:
    return RagResponse(
        type="abstain",
        summary=summary,
        clarifying_questions=questions or [],
        abstain_reason=reason,
        trace=trace,
    )


def _assemble_answer(
    req: RagRequest,
    analysis: Analysis,
    blocks: list[DraftBlock],
    evidence: list[dict],
    top_logit: float | None,
    trace: dict,
) -> RagResponse:
    summary_parts: list[str] = []
    possible_causes: list[AnswerBlock] = []
    what_to_do: list[AnswerBlock] = []
    red_flags: list[AnswerBlock] = []
    summary_cids: list[str] = []

    for b in blocks:
        ab = AnswerBlock(text=b.text, citations=b.chunk_ids)
        if b.kind == "summary":
            summary_parts.append(b.text)
            summary_cids.extend(b.chunk_ids)
        elif b.kind == "possible_causes":
            possible_causes.append(ab)
        elif b.kind == "red_flags":
            red_flags.append(ab)
        else:
            what_to_do.append(ab)

    # If all blocks were summary, also keep them cited via summary_cids;
    # otherwise summary_parts holds the overview text.
    is_med_q = (analysis.intent == "medication_question"
                and not req.policy.allow_label_dosing_text)
    lead_parts: list[str] = []
    if is_med_q:
        lead_parts.append(_MEDICATION_NOTE)
    if summary_parts:
        lead_parts.append(" ".join(summary_parts))
    lead_parts.append(_DISCLAIMER)

    by_id = {_cid(c): c for c in evidence}
    used_ids: list[str] = []
    for cid in summary_cids + [c for blk in (*possible_causes, *what_to_do, *red_flags)
                               for c in blk.citations]:
        if cid in by_id and cid not in used_ids:
            used_ids.append(cid)

    questions = (
        ["Would you like further assistance finding a doctor or pharmacist for medication advice?"]
        if is_med_q else []
    )
    return RagResponse(
        type="answer",
        summary="\n\n".join(lead_parts),
        possible_causes=possible_causes,
        what_to_do=what_to_do,
        red_flags=red_flags,
        clarifying_questions=questions,
        citations=[_citation(by_id[cid]) for cid in used_ids],
        confidence_band=_confidence_band(top_logit),
        trace=trace,
    )


def run_pipeline(
    req: RagRequest,
    *,
    retrieve_fn: Callable[..., list[dict]],
    gen_llm: LLMClient,
    judge_llm: LLMClient,
    min_relevance_logit: float,
) -> RagResponse:
    """Execute the full safety-gated MedRAG pipeline and return a RagResponse."""
    recent = [t.content for t in req.history if t.role == "user"]
    base_trace: dict = {
        "request_id": req.request_id,
        "tenant_id": req.policy.tenant_id,
    }

    # 1. Deterministic safety floor (overrides everything).
    hit = prescreen(req.message, recent=recent)
    if hit is not None:
        return escalation(
            hit.category, req,
            {**base_trace, "stage": "prescreen", "screen_source": hit.source},
            hit.rule,
        )

    # 2. Query analysis (untrusted helper; emergency flags only widen escalation).
    analysis = analyze(gen_llm, req.message, recent=recent, patient=req.patient)
    trace = {**base_trace, "intent": analysis.intent, "analyzer_source": analysis.source}
    if analysis.self_harm_suspected:
        return escalation("self_harm", req, {**trace, "stage": "analyzer"}, "analyzer.self_harm")
    if analysis.emergency_suspected:
        return escalation("emergency", req, {**trace, "stage": "analyzer"}, "analyzer.emergency")

    if analysis.intent == "greeting_or_thanks":
        return RagResponse(type="answer", summary=_GREETING_REPLY, trace={**trace, "stage": "greeting"})
    if analysis.intent == "off_topic":
        return _abstain("off_topic", {**trace, "stage": "analyzer"}, summary=_OFF_TOPIC_REPLY)
    if analysis.needs_clarification and analysis.clarifying_question:
        return RagResponse(
            type="clarify",
            clarifying_questions=[analysis.clarifying_question],
            trace={**trace, "stage": "clarify"},
        )

    # 3. Hybrid retrieval + calibrated relevance gate.
    queries = _dedup_queries(analysis, req.message)
    rerank_q = analysis.standalone_question or req.message
    chunks = retrieve_fn(req, queries=queries, rerank_query=rerank_q)
    kept = [c for c in chunks if c["logit"] >= min_relevance_logit]
    top_logit = kept[0]["logit"] if kept else (chunks[0]["logit"] if chunks else None)
    trace.update({
        "n_candidates": len(chunks),
        "n_kept": len(kept),
        "top_logit": top_logit,
        "min_relevance_logit": min_relevance_logit,
    })
    if not kept:
        return _abstain("no_relevant_evidence", {**trace, "stage": "retrieve"})

    # 4. Grounded draft generation.
    draft = generate(gen_llm, req, kept)
    trace["generator_model"] = draft.model
    if draft.dropped:
        trace["generator_dropped"] = draft.dropped
    if not draft.answerable:
        reason = draft.abstain_reason or "model_not_answerable"
        is_med = analysis.intent == "medication_question" and not req.policy.allow_label_dosing_text
        summary = _MEDICATION_NOTE if is_med else _ABSTAIN_REPLY
        questions = (["Would you like further assistance finding a doctor or pharmacist?"]
                     if is_med else [])
        return _abstain(reason, {**trace, "stage": "generate"}, summary=summary, questions=questions)

    # 5. Deterministic checks + cross-family verification.
    verified = verify(judge_llm, req, draft)
    trace["judge_model"] = verified.judge_model
    trace["verified_blocks"] = len(verified.blocks)
    trace["total_blocks"] = len(draft.blocks)
    if not verified.ok:
        return _abstain(
            verified.abstain_reason or "no_block_verified",
            {**trace, "stage": "verify"},
        )

    # 6. Assemble structured RagResponse.
    return _assemble_answer(
        req, analysis, verified.blocks, verified.evidence, top_logit,
        {**trace, "stage": "complete"},
    )
