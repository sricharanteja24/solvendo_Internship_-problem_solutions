"""Strict Pydantic data models for claims, evidence records, verification stages, and outputs."""

from __future__ import annotations

from typing import List, Literal, Optional
from pydantic import BaseModel, Field, field_validator

VerdictType = Literal["supported", "contradicted", "unverifiable"]


class ClaimInput(BaseModel):
    """Input record from Solvendo's claims.json."""

    claim_id: str
    claim: str
    stated_source: str
    as_of: str


class AnalyzedClaim(BaseModel):
    """Decomposed claim metadata produced by ClaimAnalyzer."""

    claim_id: str
    claim: str
    stated_source: str
    as_of: str
    topic: str
    official_authority: str
    required_document_type: str
    entities: List[str] = Field(default_factory=list)
    dates_mentioned: List[str] = Field(default_factory=list)
    numbers_mentioned: List[str] = Field(default_factory=list)
    atomic_propositions: List[str] = Field(default_factory=list)
    unverifiable_signals: List[str] = Field(default_factory=list)
    ambiguities_and_traps: List[str] = Field(default_factory=list)
    search_queries: List[str] = Field(default_factory=list)


class SourceDocument(BaseModel):
    """Metadata and extracted evidence passages from a retrieved document."""

    url: str
    title: str
    issuing_authority: str
    is_primary_official: bool
    authority_score: float = Field(ge=0.0, le=1.0)
    document_format: Literal["html", "pdf", "json", "csv", "text", "unavailable"] = "html"
    publication_or_status_date: Optional[str] = None
    relevant_section: Optional[str] = None
    retrieval_date: str
    extracted_passages: List[str] = Field(default_factory=list)
    access_limitation: Optional[str] = None


class ClaimEvidenceRecord(BaseModel):
    """Complete evidence dossier stored per claim under evidence/claim_evidence/."""

    claim_id: str
    claim: str
    stated_source: str
    as_of: str
    topic: str
    official_authority: str
    primary_sources: List[SourceDocument] = Field(default_factory=list)
    secondary_leads: List[SourceDocument] = Field(default_factory=list)
    evidence_status: Literal[
        "direct_primary_support",
        "direct_primary_contradiction",
        "structurally_non_public",
        "no_public_primary_record_found",
    ]
    key_finding: str
    discrepancy_type: Optional[str] = None
    temporal_check_passed: bool = True
    nuance_penalty: float = Field(default=0.0, ge=0.0, le=0.35)


class Stage1Evaluation(BaseModel):
    """Output of Stage-1 Evidence Evaluation Engine."""

    claim_id: str
    verdict: VerdictType
    primary_source: str
    reasoning: str
    evidence_directness: float = Field(ge=0.0, le=1.0)
    evidence_completeness: float = Field(ge=0.0, le=1.0)
    exact_match_score: float = Field(ge=0.0, le=1.0)
    ambiguity_score: float = Field(ge=0.0, le=1.0)
    raw_llm_confidence: Optional[float] = Field(default=None, ge=0.34, le=1.0)


class Stage2Validation(BaseModel):
    """Output of Stage-2 Independent Verification Audit."""

    claim_id: str
    approved: bool
    audited_verdict: VerdictType
    source_is_authoritative: bool
    temporal_consistency_ok: bool
    all_components_checked: bool
    reasoning_follows_evidence: bool
    audit_notes: str
    calibration_adjustment: float = Field(default=0.0, ge=-0.25, le=0.10)


class FinalAnswer(BaseModel):
    """Exact Solvendo Problem B answers.json entry schema."""

    claim_id: str
    verdict: VerdictType
    confidence: float = Field(ge=0.34, le=1.0)
    primary_source: str
    reasoning: str

    @field_validator("confidence")
    @classmethod
    def round_confidence(cls, v: float) -> float:
        return round(float(v), 4)

    @field_validator("reasoning")
    @classmethod
    def non_empty_reasoning(cls, v: str) -> str:
        if not v or not v.strip():
            raise ValueError("reasoning must not be empty")
        return v.strip()


class ClaimsCheckOutput(BaseModel):
    """Exact Solvendo Problem B claims_check.json schema."""

    expected_correct: int = Field(ge=0, le=30)
    expected_brier: float = Field(ge=0.0, le=2.0)
    how_you_measured: str
