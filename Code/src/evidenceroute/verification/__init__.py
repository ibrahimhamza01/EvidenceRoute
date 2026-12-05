"""Strategy-independent claim verification (issue #30). See Code/docs/verification.md."""

from evidenceroute.verification.extract import extract_claims, split_answer
from evidenceroute.verification.provenance import check_citations
from evidenceroute.verification.schemas import (
    SUPPORT_LABELS,
    CitationCheck,
    Claim,
    VerificationReport,
    VerificationUsage,
)
from evidenceroute.verification.verifier import (
    VERIFIER_VERSION,
    ClaimJudge,
    JudgeOutput,
    Verdict,
    assess_claims,
    judge_claims,
    response_status,
    to_response_status,
    verify_answer,
)

__all__ = [
    "SUPPORT_LABELS",
    "VERIFIER_VERSION",
    "CitationCheck",
    "Claim",
    "ClaimJudge",
    "JudgeOutput",
    "Verdict",
    "VerificationReport",
    "VerificationUsage",
    "assess_claims",
    "check_citations",
    "extract_claims",
    "judge_claims",
    "response_status",
    "split_answer",
    "to_response_status",
    "verify_answer",
]
