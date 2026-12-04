"""Strategy-independent verification entry point.

``verify_answer`` extracts claims, checks citation provenance and generation context, and, when a judge is
given, records support verdicts. Without a judge every support label is ``not_checked``. Unchecked claims
never count as supported.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol

from evidenceroute.research.citations import extract_citation_ids
from evidenceroute.research.rlm.verify import unmatched_numbers
from evidenceroute.retrieval.corpus import ChunkCorpus
from evidenceroute.schemas import Chunk
from evidenceroute.verification.extract import extract_claims
from evidenceroute.verification.provenance import check_citations
from evidenceroute.verification.schemas import (
    SUPPORT_LABELS,
    SUPPORT_REASONS,
    CitationCheck,
    Claim,
    ResponseStatus,
    VerificationReport,
    VerificationUsage,
)

VERIFIER_VERSION = "0.2.0"
_INVALID = {"not_in_corpus", "metadata_mismatch", "text_mismatch"}


@dataclass(frozen=True)
class Verdict:
    label: str
    reason: str | None = None
    explanation: str = ""


@dataclass
class JudgeOutput:
    verdicts: dict[str, Verdict]
    usage: VerificationUsage = field(default_factory=VerificationUsage)


class ClaimJudge(Protocol):
    """Judge cited claims against their cited chunks and uncited claims against the generation evidence.

    ``judge_claims`` calls it at most twice: once with the cited claims and their canonical cited chunks, and
    once with the uncited claims and the canonical generation evidence. ``evidence`` maps chunk IDs to
    canonical chunks only. Return a verdict
    per claim ID. Provider failures, malformed output and budget stops must be ``not_checked`` with reason
    ``provider_error``, ``malformed_output`` or ``budget_exhausted``, never a factual label.
    """

    def judge(self, question: str, claims: Sequence[Claim], evidence: Mapping[str, Chunk]) -> JudgeOutput: ...


def response_status(claims: Sequence[Claim], citations: Sequence[CitationCheck]) -> ResponseStatus:
    """Map claim verdicts to ``ResearchResponse.verification_status``.

    not_checked: no claim was checked. unsupported: claims were checked and none is supported or partially
    supported. supported: every claim is supported and cited, and every citation is valid in the corpus.
    partial: anything else, including any unchecked claim, uncited claim or invalid citation.
    """

    checked = [claim for claim in claims if claim.support != "not_checked"]
    if not checked:
        return "not_checked"
    if not any(claim.support in {"supported", "partially_supported"} for claim in checked):
        return "unsupported"
    if (all(claim.support == "supported" and claim.citation_status == "cited" for claim in claims)
            and all(check.status == "valid" for check in citations)):
        return "supported"
    return "partial"


def to_response_status(report: VerificationReport) -> ResponseStatus:
    return response_status(report.claims, report.citations)


def _usage_sum(*items: VerificationUsage) -> VerificationUsage:
    costs = [item.estimated_cost_usd for item in items if item.estimated_cost_usd is not None]
    return VerificationUsage(
        model_calls=sum(item.model_calls for item in items),
        input_tokens=sum(item.input_tokens for item in items),
        output_tokens=sum(item.output_tokens for item in items),
        latency_seconds=sum(item.latency_seconds for item in items),
        estimated_cost_usd=sum(costs) if costs else None,
    )


def _set(claim: Claim, label: str, reason: str | None, explanation: str) -> None:
    claim.support, claim.reason, claim.explanation = label, reason, explanation


def _run_judge(judge: ClaimJudge, question: str, claims: list[Claim], evidence: dict[str, Chunk]) -> VerificationUsage:
    if not claims:
        return VerificationUsage()
    try:
        output = judge.judge(question, claims, evidence)
    except Exception as exc:  # a judge failure is never a factual verdict
        for claim in claims:
            _set(claim, "not_checked", "provider_error", type(exc).__name__)
        return VerificationUsage()
    for claim in claims:
        verdict = output.verdicts.get(claim.claim_id)
        valid = (verdict is not None and verdict.label in (*SUPPORT_LABELS, "not_checked")
                 and (verdict.reason is None or verdict.reason in SUPPORT_REASONS))
        if not valid:
            _set(claim, "not_checked", "malformed_output", "")
            continue
        _set(claim, verdict.label, verdict.reason, verdict.explanation)
    return output.usage


def judge_claims(
    question: str,
    claims: Sequence[Claim],
    *,
    corpus: ChunkCorpus | None,
    generation_ids: Sequence[str] | None,
    judge: ClaimJudge,
) -> VerificationUsage:
    """Record support verdicts on ``claims`` in place, using canonical corpus text only.

    Cited claims are judged only against the canonical records of their own cited chunks; supplied chunk text
    is never used. A cited ID missing from the corpus is dropped from that claim's evidence; if none is left
    the claim is ``insufficient_evidence`` without a model call. Without a corpus, cited claims stay
    ``not_checked``. Uncited claims are judged against the canonical records of the generation evidence, or
    are ``insufficient_evidence`` (``no_generation_evidence``) when that evidence is unknown.
    """

    cited, uncited = [], []
    for claim in claims:
        if claim.chunk_ids:
            if corpus is None:
                _set(claim, "not_checked", None, "No canonical corpus; cited evidence cannot be checked.")
            elif not any(ident in corpus for ident in claim.chunk_ids):
                _set(claim, "insufficient_evidence", None, "No cited chunk is in the canonical corpus.")
            else:
                cited.append(claim)
        elif generation_ids is None:
            _set(claim, "insufficient_evidence", "no_generation_evidence",
                 "Uncited claim; the generation evidence was not supplied.")
        elif corpus is None:
            _set(claim, "not_checked", None, "No canonical corpus; generation evidence cannot be checked.")
        else:
            uncited.append(claim)
    usages = []
    if cited:
        ids = dict.fromkeys(ident for claim in cited for ident in claim.chunk_ids if ident in corpus)
        usages.append(_run_judge(judge, question, cited, {ident: corpus.get(ident) for ident in ids}))
    if uncited:
        pool = {ident: corpus.get(ident) for ident in dict.fromkeys(generation_ids) if ident in corpus}
        if pool:
            usages.append(_run_judge(judge, question, uncited, pool))
        else:
            for claim in uncited:
                _set(claim, "insufficient_evidence", None, "No generation evidence chunk is in the canonical corpus.")
    return _usage_sum(*usages)


def assess_claims(
    answer: str,
    *,
    corpus: ChunkCorpus | None,
    supplied: Sequence[Chunk | Mapping[str, Any]] = (),
    generation_ids: Sequence[str] | None = None,
) -> tuple[list[Claim], list[CitationCheck]]:
    """Claims with citation, provenance and context status, and number signals; support stays ``not_checked``.

    ``supplied`` holds the cited records as the strategy returned them (``Chunk`` objects or metadata dicts).
    Cited IDs are the answer's markers plus the supplied records.
    """

    claims = extract_claims(answer)
    records = [chunk.model_dump() if isinstance(chunk, Chunk) else dict(chunk) for chunk in supplied]
    cited_ids = list(dict.fromkeys([*extract_citation_ids(answer), *(record["chunk_id"] for record in records)]))
    checks = check_citations(cited_ids, corpus=corpus, supplied=records, generation_ids=generation_ids)
    by_id = {check.chunk_id: check for check in checks}
    texts = {chunk.chunk_id: chunk for chunk in supplied if isinstance(chunk, Chunk)}
    if corpus is not None:
        texts.update({ident: corpus.get(ident) for ident in cited_ids if ident in corpus})
    for claim in claims:
        if not claim.chunk_ids:
            continue
        own = [by_id[ident] for ident in claim.chunk_ids]
        if any(check.status in _INVALID for check in own):
            claim.citation_status = "invalid_citation"
        if generation_ids is not None:
            claim.context_status = "in_context" if all(check.in_generation_context for check in own) else "not_in_context"
        if all(ident in texts for ident in claim.chunk_ids):
            claim.unmatched_numbers = unmatched_numbers(claim.text, [texts[ident] for ident in claim.chunk_ids])
    return claims, checks


def verify_answer(
    question: str,
    answer: str,
    cited_chunks: Sequence[Chunk],
    *,
    corpus: ChunkCorpus | None,
    generation_evidence: Sequence[Chunk] | None = None,
    judge: ClaimJudge | None = None,
) -> VerificationReport:
    """Verify one answer. ``answer`` is returned unchanged in the report."""

    generation_ids = None if generation_evidence is None else [chunk.chunk_id for chunk in generation_evidence]
    claims, checks = assess_claims(answer, corpus=corpus, supplied=cited_chunks, generation_ids=generation_ids)
    usage = VerificationUsage()
    if judge is not None:
        usage = judge_claims(question, claims, corpus=corpus, generation_ids=generation_ids, judge=judge)

    counts = {label: sum(claim.support == label for claim in claims) for label in (*SUPPORT_LABELS, "not_checked")}
    checked = len(claims) - counts["not_checked"]
    return VerificationReport(
        question=question,
        answer=answer,
        claims=claims,
        citations=checks,
        provenance_status="not_checked" if corpus is None else "checked",
        context_status="not_checked" if generation_evidence is None else "checked",
        context_missing_ids=[check.chunk_id for check in checks if check.in_generation_context is False],
        counts=counts,
        unsupported_rate=counts["unsupported"] / checked if checked else None,
        coverage=checked / len(claims) if claims else None,
        overall_status=response_status(claims, checks),
        usage=usage,
        verifier_version=VERIFIER_VERSION,
    )
