"""Verification-specific schemas. The shared ``evidenceroute.schemas`` module is not changed."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

SupportLabel = Literal["supported", "partially_supported", "unsupported", "insufficient_evidence", "not_checked"]
SUPPORT_LABELS: tuple[str, ...] = ("supported", "partially_supported", "unsupported", "insufficient_evidence")

SupportReason = Literal[
    "contradicted", "wrong_number_or_unit", "wrong_attribution", "unsupported_comparison", "beyond_evidence",
    "absence_not_established", "no_generation_evidence", "provider_error", "malformed_output", "budget_exhausted",
]
SUPPORT_REASONS: tuple[str, ...] = SupportReason.__args__

CitationStatus = Literal["cited", "uncited", "invalid_citation"]
ProvenanceStatus = Literal["valid", "not_in_corpus", "metadata_mismatch", "text_mismatch", "not_checked"]
ContextStatus = Literal["in_context", "not_in_context", "not_checked"]
ClaimKind = Literal["sentence", "bullet", "table_row"]
ResponseStatus = Literal["not_checked", "supported", "partial", "unsupported"]


class CitationCheck(BaseModel):
    """Provenance of one cited chunk. Says nothing about whether it supports a claim."""

    chunk_id: str
    status: ProvenanceStatus
    mismatched_fields: list[str] = Field(default_factory=list)
    in_generation_context: bool | None = None


class Claim(BaseModel):
    claim_id: str
    text: str
    raw_text: str
    kind: ClaimKind
    line: int
    start: int
    end: int
    context: str | None = None
    chunk_ids: list[str] = Field(default_factory=list)
    citation_status: CitationStatus = "uncited"
    context_status: ContextStatus = "not_checked"
    support: SupportLabel = "not_checked"
    reason: SupportReason | None = None
    explanation: str = ""
    unmatched_numbers: list[str] = Field(default_factory=list)


class VerificationUsage(BaseModel):
    model_calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    latency_seconds: float = 0.0
    estimated_cost_usd: float | None = None


class VerificationReport(BaseModel):
    question: str
    answer: str
    claims: list[Claim]
    citations: list[CitationCheck]
    provenance_status: Literal["checked", "not_checked"]
    context_status: Literal["checked", "not_checked"]
    context_missing_ids: list[str] = Field(default_factory=list)
    counts: dict[str, int]
    unsupported_rate: float | None
    coverage: float | None
    overall_status: ResponseStatus
    usage: VerificationUsage = Field(default_factory=VerificationUsage)
    verifier_version: str
