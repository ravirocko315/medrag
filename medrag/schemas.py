from pydantic import BaseModel
from typing import Literal

class Turn(BaseModel):
    role: Literal["user", "assistant"]
    content: str

class PatientContext(BaseModel):
    age_years: float | None = None
    sex_at_birth: Literal["male", "female", "intersex", "unknown"] = "unknown"
    pregnant: bool | None = None
    country: str | None = None

class RagPolicy(BaseModel):
    tenant_id: str = "global"
    allowed_intents: list[str] = ["disease_info", "symptom_triage", "drug_info", "prevention"]
    min_evidence_tier: int = 3
    allow_label_dosing_text: bool = False
    emergency_number: str = "911"
    languages: list[str] = ["en"]
    pin_kb_version: str | None = None

class RagRequest(BaseModel):
    request_id: str
    message: str
    history: list[Turn] = []
    patient: PatientContext = PatientContext()
    policy: RagPolicy = RagPolicy()

class Citation(BaseModel):
    id: str
    title: str
    source: str
    url: str | None = None
    pub_date: str | None = None
    version: str | None = None
    section: str | None = None
    evidence_tier: int

class AnswerBlock(BaseModel):
    text: str
    citations: list[str]

class RagResponse(BaseModel):
    type: Literal["answer", "clarify", "escalation", "abstain"]
    summary: str | None = None
    possible_causes: list[AnswerBlock] = []
    what_to_do: list[AnswerBlock] = []
    red_flags: list[AnswerBlock] = []
    clarifying_questions: list[str] = []
    citations: list[Citation] = []
    confidence_band: Literal["high", "moderate", "low"] | None = None
    abstain_reason: str | None = None
    trace: dict = {}
