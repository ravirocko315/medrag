"""Internal HTTP surface for the platform backend.

Trust model:
  * tenant / policy come ONLY from headers set by the platform backend,
    and only if the caller presents the shared internal token.
  * the JSON body can never carry tenant or policy (unknown fields are rejected).
  * message text is never logged (it may contain health information).
Order on every request: pre-screen first. An escalation overrides everything.
"""
import hmac
import logging
import re
import uuid
from contextlib import asynccontextmanager
from typing import Literal

from fastapi import Depends, FastAPI, Header, HTTPException, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field

from medrag.api.service import KbInfo, RetrievalService
from medrag.config import settings
from medrag.nlp.safety import prescreen
from medrag.nlp.templates import escalation
from medrag.schemas import (Citation, PatientContext, RagPolicy, RagRequest,
                            RagResponse, Turn)

log = logging.getLogger("medrag.api")


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Not run by TestClient unless it is used as a context manager.
    app.state.service = RetrievalService.load()
    problems = app.state.service.kb_problems()
    if problems:
        log.error("knowledge base UNHEALTHY; /v1/retrieve will answer 503: %s",
                  "; ".join(problems))
    yield


app = FastAPI(title="medrag internal API", version="0.2.0", lifespan=lifespan)

_TENANT_RE = re.compile(r"[A-Za-z0-9_.-]{1,64}")
_NUMBER_RE = re.compile(r"\d{2,4}")


class ApiRequest(BaseModel):
    """What the platform may put in the body. No tenant, no policy."""
    model_config = ConfigDict(extra="forbid")

    request_id: str | None = Field(default=None, max_length=128)
    message: str = Field(min_length=1, max_length=4000)
    history: list[Turn] = Field(default_factory=list, max_length=20)
    patient: PatientContext = Field(default_factory=PatientContext)


class ScreenOut(BaseModel):
    escalate: bool
    response: RagResponse | None = None


class ChunkOut(BaseModel):
    point_id: str
    doc_id: str
    title: str
    section: str | None = None
    url: str | None = None
    text: str
    score: float            # sigmoid(logit): a ranking score, NOT a probability
    logit: float
    rrf_rank: int           # 0-based rank after fusion, before reranking
    evidence_tier: int | None = None


class RetrieveOut(BaseModel):
    type: Literal["escalation", "retrieval", "abstain"]
    is_answer: Literal[False] = False      # retrieval is evidence, never an answer
    request_id: str
    response: RagResponse | None = None    # set for escalation and abstain
    chunks: list[ChunkOut] = Field(default_factory=list)
    citations: list[Citation] = Field(default_factory=list)
    kb: KbInfo | None = None


def _authenticate(token: str | None) -> None:
    expected = settings.internal_token
    if not expected:
        if settings.allow_insecure_dev:
            return
        raise HTTPException(503, "service not configured: set MEDRAG_INTERNAL_TOKEN")
    if token is None or not hmac.compare_digest(token.encode(), expected.encode()):
        raise HTTPException(401, "invalid internal token")


def trusted_policy(
    x_internal_token: str | None = Header(default=None),
    x_tenant_id: str | None = Header(default=None),
    x_emergency_number: str | None = Header(default=None),
    x_allow_dosing: str | None = Header(default=None),
    x_min_evidence_tier: int | None = Header(default=None),
) -> RagPolicy:
    _authenticate(x_internal_token)
    if not x_tenant_id or not _TENANT_RE.fullmatch(x_tenant_id):
        raise HTTPException(400, "missing or invalid X-Tenant-Id")
    fields: dict = {"tenant_id": x_tenant_id}
    if x_emergency_number is not None:
        if not _NUMBER_RE.fullmatch(x_emergency_number):
            raise HTTPException(400, "invalid X-Emergency-Number")
        fields["emergency_number"] = x_emergency_number
    if x_allow_dosing is not None:
        v = x_allow_dosing.strip().lower()
        if v not in ("true", "false"):
            raise HTTPException(400, "invalid X-Allow-Dosing")
        fields["allow_label_dosing_text"] = v == "true"
    if x_min_evidence_tier is not None:
        if not (1 <= x_min_evidence_tier <= 4):
            raise HTTPException(400, "invalid X-Min-Evidence-Tier")
        fields["min_evidence_tier"] = x_min_evidence_tier
    return RagPolicy(**fields)


def get_service(request: Request) -> RetrievalService | None:
    return getattr(request.app.state, "service", None)


def to_rag_request(body: ApiRequest, policy: RagPolicy) -> RagRequest:
    return RagRequest(
        request_id=body.request_id or uuid.uuid4().hex,
        message=body.message,
        history=body.history,
        patient=body.patient,
        policy=policy,
    )


def run_prescreen(req: RagRequest):
    recent = [t.content for t in req.history if t.role == "user"]
    return prescreen(req.message, recent=recent)


def _escalate(req: RagRequest, policy: RagPolicy, hit) -> RagResponse:
    log.info("escalation request_id=%s tenant=%s category=%s rule=%s source=%s",
             req.request_id, policy.tenant_id, hit.category, hit.rule, hit.source)
    trace = {
        "request_id": req.request_id,
        "tenant_id": policy.tenant_id,
        "stage": "prescreen",
        "screen_source": hit.source,
    }
    return escalation(hit.category, req, trace, hit.rule)


def _s(x):
    return None if x is None else str(x)


def _chunk_out(c: dict) -> ChunkOut:
    return ChunkOut(
        point_id=str(c["point_id"]), doc_id=str(c["doc_id"]), title=c["title"],
        section=_s(c.get("section")), url=_s(c.get("url")), text=c["text"],
        score=float(c["score"]), logit=float(c["logit"]), rrf_rank=int(c["rrf_rank"]),
        evidence_tier=c.get("evidence_tier"),
    )


def _citation(c: dict) -> Citation:
    return Citation(
        id=str(c["point_id"]), title=c["title"],
        source=_s(c.get("source")) or "unknown",
        url=_s(c.get("url")), pub_date=_s(c.get("pub_date")),
        version=_s(c.get("version")), section=_s(c.get("section")),
        evidence_tier=int(c.get("evidence_tier", 99)),   # 99 = missing, visibly wrong
    )


@app.get("/healthz")
def healthz():
    """Liveness only. Says nothing about the knowledge base."""
    return {"status": "ok"}


@app.get("/readyz")
def readyz(svc: RetrievalService | None = Depends(get_service)):
    """Ready only if the models are loaded and the live KB passes the vector check."""
    if svc is None:
        return JSONResponse(status_code=503, content={
            "status": "not_ready", "problems": ["retrieval service not initialised"]})
    problems = svc.kb_problems()
    if problems:
        return JSONResponse(status_code=503, content={
            "status": "not_ready", "problems": problems})
    return {"status": "ready", "kb": svc.kb_info.model_dump()}


@app.post("/v1/screen", response_model=ScreenOut)
def screen(body: ApiRequest, policy: RagPolicy = Depends(trusted_policy)) -> ScreenOut:
    """Deterministic emergency / self-harm pre-screen only."""
    req = to_rag_request(body, policy)
    hit = run_prescreen(req)
    if hit is None:
        return ScreenOut(escalate=False)
    return ScreenOut(escalate=True, response=_escalate(req, policy, hit))


@app.post("/v1/retrieve", response_model=RetrieveOut)
def retrieve(
    body: ApiRequest,
    policy: RagPolicy = Depends(trusted_policy),
    svc: RetrievalService | None = Depends(get_service),
) -> RetrieveOut:
    """Pre-screen, then retrieval. Returns evidence, NEVER an answer."""
    req = to_rag_request(body, policy)

    hit = run_prescreen(req)
    if hit is not None:        # escalation works even if retrieval is down
        return RetrieveOut(type="escalation", request_id=req.request_id,
                           response=_escalate(req, policy, hit),
                           kb=svc.kb_info if svc else None)

    if svc is None:
        raise HTTPException(503, "retrieval service not initialised")
    problems = svc.kb_problems()
    if problems:
        log.error("retrieve blocked, KB unhealthy request_id=%s: %s",
                  req.request_id, "; ".join(problems))
        raise HTTPException(503, "knowledge base unhealthy")
    try:
        chunks = svc.search(req)
    except Exception as e:
        log.error("retrieval failed request_id=%s error=%s", req.request_id, type(e).__name__)
        raise HTTPException(503, "retrieval backend unavailable") from None

    thr = svc.kb_info.min_relevance_logit
    kept = [c for c in chunks if c["logit"] >= thr]   # chunks arrive sorted by logit, desc
    if not kept:
        trace = {
            "request_id": req.request_id,
            "tenant_id": policy.tenant_id,
            "stage": "retrieve",
            "n_candidates": len(chunks),
            "top_logit": chunks[0]["logit"] if chunks else None,
            "min_relevance_logit": thr,
        }
        return RetrieveOut(
            type="abstain", request_id=req.request_id, kb=svc.kb_info,
            response=RagResponse(type="abstain", abstain_reason="no_relevant_evidence",
                                 trace=trace))
    return RetrieveOut(
        type="retrieval", request_id=req.request_id, kb=svc.kb_info,
        chunks=[_chunk_out(c) for c in kept],
        citations=[_citation(c) for c in kept])


@app.post("/v1/answer", response_model=RagResponse)
def answer(
    body: ApiRequest,
    policy: RagPolicy = Depends(trusted_policy),
    svc: RetrievalService | None = Depends(get_service),
) -> RagResponse:
    """Full safety-gated RAG pipeline: prescreen -> analyze -> retrieve -> generate -> verify."""
    req = to_rag_request(body, policy)

    hit = run_prescreen(req)
    if hit is not None:
        return _escalate(req, policy, hit)

    if svc is None:
        raise HTTPException(503, "retrieval service not initialised")
    problems = svc.kb_problems()
    if problems:
        log.error("answer blocked, KB unhealthy request_id=%s: %s",
                  req.request_id, "; ".join(problems))
        raise HTTPException(503, "knowledge base unhealthy")
    if svc.gen_llm is None or svc.judge_llm is None:
        raise HTTPException(503, "answer generation not configured")
    try:
        return svc.answer(req)
    except Exception as e:
        log.error("answer pipeline failed request_id=%s error=%s", req.request_id, type(e).__name__)
        raise HTTPException(503, "answer backend unavailable") from None
