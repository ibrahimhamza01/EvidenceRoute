"""Citation provenance against the canonical corpus, kept separate from factual support."""

from __future__ import annotations

import hashlib
from collections.abc import Iterable, Mapping, Sequence
from typing import Any

from evidenceroute.retrieval.corpus import ChunkCorpus
from evidenceroute.schemas import Chunk
from evidenceroute.verification.schemas import CitationCheck

COMPARED_FIELDS = (
    "document_id", "company_name", "ticker", "fiscal_year", "section_id", "section_name", "chunk_index",
    "char_start", "char_end", "source_url",
)


def text_sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _as_record(chunk: Chunk | Mapping[str, Any]) -> Mapping[str, Any]:
    return chunk.model_dump() if isinstance(chunk, Chunk) else chunk


def _compare(supplied: Mapping[str, Any], canonical: Chunk) -> tuple[list[str], bool]:
    fields = [name for name in COMPARED_FIELDS if name in supplied and supplied[name] != getattr(canonical, name)]
    if "text" in supplied:
        text_ok = supplied["text"] == canonical.text
    elif supplied.get("text_sha256"):
        text_ok = supplied["text_sha256"] == text_sha256(canonical.text)
    else:
        text_ok = True
    return fields, text_ok


def check_citations(
    cited_ids: Iterable[str],
    *,
    corpus: ChunkCorpus | None,
    supplied: Sequence[Chunk | Mapping[str, Any]] = (),
    generation_ids: Iterable[str] | None = None,
) -> list[CitationCheck]:
    """One check per cited ID, in order.

    ``supplied`` holds the cited records as the strategy returned them (``Chunk`` objects, or dicts with
    metadata and ``text`` or ``text_sha256``); fields that are present are compared with the canonical record.
    ``generation_ids`` is the evidence supplied to the generation model; ``None`` means it is unknown.
    """

    by_id = {record["chunk_id"]: record for record in map(_as_record, supplied)}
    context = None if generation_ids is None else set(generation_ids)
    checks = []
    for chunk_id in dict.fromkeys(cited_ids):
        in_context = None if context is None else chunk_id in context
        if corpus is None:
            checks.append(CitationCheck(chunk_id=chunk_id, status="not_checked", in_generation_context=in_context))
            continue
        canonical = corpus.get(chunk_id)
        if canonical is None:
            checks.append(CitationCheck(chunk_id=chunk_id, status="not_in_corpus", in_generation_context=in_context))
            continue
        fields, text_ok = _compare(by_id[chunk_id], canonical) if chunk_id in by_id else ([], True)
        status = "metadata_mismatch" if fields else "valid" if text_ok else "text_mismatch"
        if fields and not text_ok:
            fields = [*fields, "text"]
        checks.append(CitationCheck(chunk_id=chunk_id, status=status, mismatched_fields=fields,
                                    in_generation_context=in_context))
    return checks
