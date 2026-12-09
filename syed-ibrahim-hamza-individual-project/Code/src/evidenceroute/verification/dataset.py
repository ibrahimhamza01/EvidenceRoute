"""Answer records, unlabeled candidate claim rows, split assignment and dataset validators.

Gold labels, reviewer notes and agreement are human work: nothing here fills them in.
"""

from __future__ import annotations

import csv
import hashlib
import json
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from evidenceroute.research.citations import extract_citation_ids
from evidenceroute.retrieval.corpus import ChunkCorpus
from evidenceroute.verification.extract import clean_text, extract_claims, split_answer
from evidenceroute.verification.provenance import COMPARED_FIELDS, text_sha256
from evidenceroute.verification.schemas import SUPPORT_LABELS, SUPPORT_REASONS
from evidenceroute.verification.verifier import assess_claims

SPLITS = ("dev", "heldout")
CLAIM_ORIGINS = ("generated", "constructed_perturbation", "constructed_manual")
HUMAN_FIELDS = ("gold_label", "gold_reason", "label_explanation", "reviewer", "reviewer_notes", "second_label",
                "second_reviewer")
CLAIM_COLUMNS = (
    "claim_id", "source_answer_id", "question_id", "question_group", "question", "answer_excerpt", "claim_text",
    "claim_kind", "cited_chunk_ids", "citation_status", "provenance_status", "context_status", "claim_origin",
    "derived_from_claim_id", "source_strategy", "model_name", "retrieval_settings", "answer_record_path",
    "answer_text_source", *HUMAN_FIELDS, "split",
)
REQUIRED_CLAIM_FIELDS = ("claim_id", "question_group", "question", "claim_text", "claim_origin", "split")
EXTRACTION_COLUMNS = ("answer_id", "line", "span_text", "is_factual_claim", "expected_chunk_ids", "annotator", "notes")
MIN_HELDOUT_PER_LABEL = 8
MIN_EXTRACTION_ANSWERS = 20
_PROVENANCE_ORDER = ("not_in_corpus", "metadata_mismatch", "text_mismatch", "not_checked", "valid")


class EvidenceRef(BaseModel):
    chunk_id: str
    text_sha256: str | None = None


class AnswerRecord(BaseModel):
    """One saved answer with what is needed to check it later. Chunk text is kept as hashes only."""

    answer_id: str
    question_id: str | None = None
    question: str
    strategy: str
    model_name: str | None = None
    retrieval_settings: dict[str, Any] = Field(default_factory=dict)
    answer: str
    raw_llm_output: str | None = None
    answer_replaced: bool = False
    cited_chunks: list[dict[str, Any]] = Field(default_factory=list)
    generation_evidence: list[EvidenceRef] | None = None
    corpus_fingerprint: str | None = None
    usage: dict[str, Any] = Field(default_factory=dict)
    test_data: bool
    source: str


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def normalize_question(question: str) -> str:
    return " ".join(question.lower().split())


def make_answer_id(strategy: str, question: str, answer: str, raw: str | None = None) -> str:
    return f"{strategy}-{_sha(normalize_question(question))[:8]}-{_sha(answer + chr(0) + (raw or ''))[:10]}"


def chunk_reference(chunk: Any) -> dict[str, Any]:
    """Metadata of a cited chunk plus a hash of its text, from a ``Chunk`` or a dict."""

    record = chunk.model_dump() if hasattr(chunk, "model_dump") else dict(chunk)
    reference = {key: record[key] for key in ("chunk_id", *COMPARED_FIELDS) if key in record}
    if record.get("text"):
        reference["text_sha256"] = text_sha256(record["text"])
    elif record.get("text_sha256"):
        reference["text_sha256"] = record["text_sha256"]
    return reference


def save_record(record: AnswerRecord, out_dir: Path | str) -> Path:
    path = Path(out_dir) / f"{record.answer_id}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(record.model_dump_json(indent=2) + "\n", encoding="utf-8")
    return path


def load_records(paths: Iterable[Path | str]) -> dict[Path, AnswerRecord]:
    files: list[Path] = []
    for path in map(Path, paths):
        files.extend(sorted(path.glob("*.json")) if path.is_dir() else [path])
    return {file: AnswerRecord.model_validate_json(file.read_text(encoding="utf-8")) for file in files}


# --- RLM reports -------------------------------------------------------------------------------------------

def _answer_node(data: Any, depth: int = 0) -> dict | None:
    if isinstance(data, dict):
        if isinstance(data.get("answer"), str) and isinstance(data.get("question"), str):
            return data
        if depth < 4:
            for value in data.values():
                found = _answer_node(value, depth + 1)
                if found is not None:
                    return found
    return None


def record_from_rlm_report(data: dict, source: str) -> AnswerRecord:
    """Read a saved RLM report: the current ``_report`` format or an older nested one.

    Generation evidence is taken from ``inspected_evidence_ids`` when present; otherwise it is unknown and the
    context check will be ``not_checked``. Runs that were not live Bedrock calls, and any replay, are marked as test data.
    """

    node = _answer_node(data)
    if node is None:
        raise ValueError(f"{source}: no answer found")
    answer, question = node["answer"], node["question"].strip()
    supplied = [item for key in ("answer_citations", "citations") for item in node.get(key) or []
                if isinstance(item, dict) and item.get("chunk_id")]
    references = {item["chunk_id"]: chunk_reference(item) for item in supplied}
    for ident in [*extract_citation_ids(answer), *node.get("citation_ids", [])]:
        references.setdefault(ident, {"chunk_id": ident})
    inspected = node.get("inspected_evidence_ids")
    model = node.get("model_name") or data.get("model_name")
    # A replay (a "replay" key, or a mode mentioning replay) is test data even when it names a Claude model.
    replay = any("replay" in str(key).lower() for key in (*data, *node)) or any(
        "replay" in str(source.get("mode") or "").lower() for source in (data, node))
    live = not replay and (str(data.get("mode") or "").startswith("live") or str(model or "").startswith(
        ("us.anthropic.", "anthropic.", "claude-")))
    settings = {"source_format": "rlm_report"}
    if isinstance(data.get("retrieval"), dict):  # settings only; some reports also keep retrieved results here
        settings["retrieval"] = {key: value for key, value in data["retrieval"].items()
                                 if isinstance(value, (str, int, float, bool)) or value is None}
    if node.get("retrieval_mode"):
        settings["retrieval_mode"] = node["retrieval_mode"]
    usage = {key: node[key] for key in ("input_tokens", "output_tokens", "approximate_cost_usd", "latency_seconds")
             if key in node}
    return AnswerRecord(
        answer_id=make_answer_id("rlm", question, answer),
        question_id=node.get("question_id") if str(node.get("question_id") or "").startswith("q") else None,
        question=question,
        strategy="rlm",
        model_name=model,
        retrieval_settings=settings,
        answer=answer,
        cited_chunks=list(references.values()),
        generation_evidence=None if inspected is None else [EvidenceRef(chunk_id=ident) for ident in inspected],
        usage=usage,
        test_data=not live,
        source=source,
    )


# --- Splits ------------------------------------------------------------------------------------------------

def load_benchmark(path: Path | str) -> dict[str, tuple[str, str]]:
    """Normalized benchmark question -> (question_id, eval_split)."""

    with Path(path).open(encoding="utf-8", newline="") as stream:
        return {normalize_question(row["question"]): (row["question_id"], row["eval_split"])
                for row in csv.DictReader(stream)}


def load_groups(path: Path | str | None) -> dict[str, tuple[str, str]]:
    """Normalized question -> (question_group, split or "")."""

    if path is None or not Path(path).is_file():
        return {}
    with Path(path).open(encoding="utf-8", newline="") as stream:
        return {normalize_question(row["question"]): (row["question_group"], (row.get("split") or "").strip())
                for row in csv.DictReader(stream)}


def assign_split(question: str, benchmark: Mapping[str, tuple[str, str]],
                 groups: Mapping[str, tuple[str, str]]) -> tuple[str | None, str, str]:
    """(question_id, question_group, split) for a source question.

    Benchmark questions keep the benchmark eval_split; a group containing a benchmark question takes that split.
    Otherwise the split given in question_groups.csv, else a deterministic hash of the group (about 2:1).
    """

    key = normalize_question(question)
    question_id = benchmark.get(key, (None, ""))[0]
    group, group_split = groups.get(key, (question_id or f"g-{_sha(key)[:8]}", ""))
    members = [member for member, (name, _) in groups.items() if name == group] or [key]
    benchmark_splits = {benchmark[member][1] for member in members if member in benchmark}
    if benchmark_splits:
        split = sorted(benchmark_splits)[0]
    elif group_split:
        split = group_split
    else:
        split = "heldout" if int(_sha(group)[:8], 16) % 3 == 0 else "dev"
    return question_id, group, split


# --- Candidate claim rows ----------------------------------------------------------------------------------

def _provenance(claim, checks) -> str:
    if not claim.chunk_ids:
        return "not_applicable"
    statuses = {check.status for check in checks if check.chunk_id in claim.chunk_ids}
    return next(status for status in _PROVENANCE_ORDER if status in statuses)


EXCERPT_CHARS = 800


def excerpt_around(line: str, start: int, end: int, limit: int = EXCERPT_CHARS) -> str:
    """The answer line, or a window of about ``limit`` characters that contains the claim span, with "…" marks."""

    if len(line) <= limit:
        return line
    margin = max(0, (limit - (end - start)) // 2)
    left = max(0, min(start - margin, len(line) - limit))
    right = max(end, left + limit)
    return ("…" if left else "") + line[left:right] + ("…" if right < len(line) else "")


def candidate_rows(record: AnswerRecord, *, record_path: str, corpus: ChunkCorpus | None,
                   benchmark: Mapping[str, tuple[str, str]], groups: Mapping[str, tuple[str, str]]) -> list[dict]:
    """Unlabeled claim rows for one answer. Test-data records are refused."""

    if record.test_data:
        raise ValueError(f"{record.answer_id} is test data (mock, offline or non-agreed settings); "
                         "it cannot become dataset claims")
    question_id, group, split = assign_split(record.question, benchmark, groups)
    question_id = question_id or record.question_id
    generation_ids = None if record.generation_evidence is None else [ref.chunk_id for ref in record.generation_evidence]
    texts = [("final_answer", record.answer)]
    if record.raw_llm_output and record.raw_llm_output.strip() != record.answer.strip():
        texts.append(("raw_llm_output", record.raw_llm_output))
    rows = []
    for source, text in texts:
        supplied = record.cited_chunks if source == "final_answer" else []
        claims, checks = assess_claims(text, corpus=corpus, supplied=supplied, generation_ids=generation_ids)
        lines = text.splitlines()
        prefix = "" if source == "final_answer" else "r"
        for claim in claims:
            excerpt = excerpt_around(lines[claim.line], claim.start, claim.end)
            if claim.kind == "table_row" and claim.context:
                excerpt = f"{claim.context}\n{excerpt}"
            row = dict.fromkeys(CLAIM_COLUMNS, "")
            row.update(
                claim_id=f"{record.answer_id}-{prefix}{claim.claim_id}", source_answer_id=record.answer_id,
                question_id=question_id or "", question_group=group, question=record.question,
                answer_excerpt=excerpt, claim_text=claim.text, claim_kind=claim.kind,
                cited_chunk_ids=";".join(claim.chunk_ids), citation_status=claim.citation_status,
                provenance_status=_provenance(claim, checks), context_status=claim.context_status,
                claim_origin="generated", source_strategy=record.strategy, model_name=record.model_name or "",
                retrieval_settings=json.dumps(record.retrieval_settings, sort_keys=True),
                answer_record_path=record_path, answer_text_source=source, split=split,
            )
            rows.append(row)
    return rows


def read_rows(path: Path | str) -> list[dict]:
    with Path(path).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def write_rows(path: Path | str, rows: Sequence[Mapping], columns: Sequence[str]) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with Path(path).open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(columns))
        writer.writeheader()
        writer.writerows(rows)


# --- Validators --------------------------------------------------------------------------------------------

def validate_claims(rows: Sequence[Mapping[str, str]], *, benchmark_splits: Mapping[str, str],
                    corpus: ChunkCorpus | None = None) -> tuple[list[str], list[str], dict]:
    """(errors, warnings, counts) for a claim dataset. ``benchmark_splits`` maps question_id -> eval_split."""

    errors: list[str] = []
    warnings: list[str] = []
    seen: dict[str, Mapping[str, str]] = {}
    group_splits: dict[str, set[str]] = {}
    for number, row in enumerate(rows, start=2):
        where = f"row {number} ({row.get('claim_id') or '?'})"
        missing = [name for name in REQUIRED_CLAIM_FIELDS if not (row.get(name) or "").strip()]
        if missing:
            errors.append(f"{where}: missing {', '.join(missing)}")
        if row.get("claim_id") in seen:
            errors.append(f"{where}: duplicate claim_id")
        seen.setdefault(row.get("claim_id"), row)
        if row.get("split") not in SPLITS:
            errors.append(f"{where}: split must be one of {SPLITS}")
        if row.get("claim_origin") not in CLAIM_ORIGINS:
            errors.append(f"{where}: claim_origin must be one of {CLAIM_ORIGINS}")
        for name in ("gold_label", "second_label"):
            if row.get(name) and row[name] not in SUPPORT_LABELS:
                errors.append(f"{where}: {name} must be blank or one of {SUPPORT_LABELS}")
        if row.get("gold_reason") and row["gold_reason"] not in SUPPORT_REASONS:
            errors.append(f"{where}: gold_reason must be blank or one of the documented reasons")
        question_id = row.get("question_id") or ""
        if question_id in benchmark_splits and row.get("split") != benchmark_splits[question_id]:
            errors.append(f"{where}: {question_id} is {benchmark_splits[question_id]} in the benchmark")
        group_splits.setdefault(row.get("question_group") or "", set()).add(row.get("split") or "")
        if corpus is not None:
            for ident in filter(None, (row.get("cited_chunk_ids") or "").split(";")):
                if ident not in corpus:
                    errors.append(f"{where}: cited chunk {ident} is not in the corpus")
    for group, splits in sorted(group_splits.items()):
        if group and len(splits & set(SPLITS)) > 1:
            errors.append(f"question_group {group} appears in both splits")
    for row in rows:
        parent_id = row.get("derived_from_claim_id") or ""
        if row.get("claim_origin") == "constructed_perturbation" and not parent_id:
            errors.append(f"{row.get('claim_id')}: a perturbation needs derived_from_claim_id")
        if parent_id:
            parent = seen.get(parent_id)
            if parent is None:
                errors.append(f"{row.get('claim_id')}: derived_from_claim_id {parent_id} not found")
            elif parent.get("split") != row.get("split"):
                errors.append(f"{row.get('claim_id')}: split differs from its parent {parent_id}")
    counts = {
        "by_split_label": dict(Counter(f"{row.get('split')}/{row.get('gold_label') or 'unlabeled'}" for row in rows)),
        "by_split_origin": dict(Counter(f"{row.get('split')}/{row.get('claim_origin')}" for row in rows)),
        "total": len(rows),
    }
    heldout = Counter(row.get("gold_label") for row in rows if row.get("split") == "heldout" and row.get("gold_label"))
    for label in SUPPORT_LABELS:
        if heldout[label] < MIN_HELDOUT_PER_LABEL:
            warnings.append(f"heldout has {heldout[label]} {label} claims (target >= {MIN_HELDOUT_PER_LABEL})")
    return errors, warnings, counts


def _span_key(text: str) -> str:
    return clean_text(text).lower().strip(" -*•>")


def extraction_rows(record: AnswerRecord) -> list[dict]:
    """One row per sentence, bullet sentence, table row and heading of the final answer; annotations blank."""

    return [{**dict.fromkeys(EXTRACTION_COLUMNS, ""), "answer_id": record.answer_id, "line": segment.line,
             "span_text": segment.raw_text} for segment in split_answer(record.answer)]


def validate_extraction(rows: Sequence[Mapping[str, str]],
                        records: Mapping[str, AnswerRecord]) -> tuple[list[str], list[str], dict]:
    """(errors, warnings, metrics). Precision and recall use answers whose rows are all annotated."""

    errors: list[str] = []
    warnings: list[str] = []
    by_answer: dict[str, list[Mapping[str, str]]] = {}
    for number, row in enumerate(rows, start=2):
        if row.get("answer_id") not in records:
            errors.append(f"row {number}: unknown answer_id {row.get('answer_id')}")
        if (row.get("is_factual_claim") or "").strip() not in {"", "yes", "no"}:
            errors.append(f"row {number}: is_factual_claim must be blank, yes or no")
        by_answer.setdefault(row.get("answer_id") or "", []).append(row)
    if len(by_answer) < MIN_EXTRACTION_ANSWERS:
        warnings.append(f"{len(by_answer)} answers in the extraction check (target >= {MIN_EXTRACTION_ANSWERS})")
    annotated = [answer_id for answer_id, items in by_answer.items()
                 if answer_id in records and all((item.get("is_factual_claim") or "").strip() for item in items)]
    if not annotated:
        return errors, warnings, {"status": "not annotated", "answers": len(by_answer)}
    tp = fp = fn = cited_ok = cited_total = 0
    for answer_id in annotated:
        gold = {_span_key(item["span_text"]): item for item in by_answer[answer_id] if item["is_factual_claim"] == "yes"}
        predicted = {_span_key(claim.raw_text): claim for claim in extract_claims(records[answer_id].answer)}
        tp += len(gold.keys() & predicted.keys())
        fp += len(predicted.keys() - gold.keys())
        fn += len(gold.keys() - predicted.keys())
        for key in gold.keys() & predicted.keys():
            expected = (gold[key].get("expected_chunk_ids") or "").strip()
            if expected:
                cited_total += 1
                wanted = [] if expected == "none" else [ident for ident in expected.split(";") if ident]
                cited_ok += predicted[key].chunk_ids == wanted
    return errors, warnings, {
        "status": "annotated", "answers": len(annotated), "true_positives": tp, "false_positives": fp,
        "false_negatives": fn, "precision": tp / (tp + fp) if tp + fp else None,
        "recall": tp / (tp + fn) if tp + fn else None,
        "citation_association_accuracy": cited_ok / cited_total if cited_total else None,
    }


# --- Labeling round trip -----------------------------------------------------------------------------------

LABEL_SHEET_COLUMNS = ("sheet_id", "question", "claim", "gold_label", "gold_reason", "label_explanation", "reviewer",
                       "reviewer_notes")
_FIRST = {"gold_label": "gold_label", "gold_reason": "gold_reason", "label_explanation": "label_explanation",
          "reviewer": "reviewer", "reviewer_notes": "reviewer_notes"}
_SECOND = {"gold_label": "second_label", "reviewer": "second_reviewer"}


def merge_labels(claim_rows: Sequence[dict], label_rows: Sequence[Mapping[str, str]], key: Mapping[str, str], *,
                 second: bool = False, force: bool = False) -> tuple[list[dict], list[str], int]:
    """(updated claim rows, errors, rows merged). Labels come from a labeling sheet; ``key`` maps sheet_id -> claim_id.

    With ``second`` the label and reviewer go to second_label and second_reviewer. A different non-empty value
    already in claims.csv is an error unless ``force``. Nothing is changed when there is any error.
    """

    columns = _SECOND if second else _FIRST
    by_id = {row["claim_id"]: dict(row) for row in claim_rows}
    errors: list[str] = []
    merged = 0
    for number, item in enumerate(label_rows, start=2):
        values = {name: (item.get(name) or "").strip() for name in columns}
        if not any(values.values()):
            continue
        claim_id = key.get(item.get("sheet_id") or "")
        where = f"row {number} ({item.get('sheet_id')})"
        if claim_id not in by_id:
            errors.append(f"{where}: sheet_id not in the key or claim not in claims.csv")
            continue
        if values["gold_label"] not in SUPPORT_LABELS:
            errors.append(f"{where}: gold_label must be one of {SUPPORT_LABELS}")
        if values.get("gold_reason") and values["gold_reason"] not in SUPPORT_REASONS:
            errors.append(f"{where}: gold_reason must be blank or one of the documented reasons")
        row = by_id[claim_id]
        for source, target in columns.items():
            if row.get(target) and values[source] and row[target] != values[source] and not force:
                errors.append(f"{where}: {target} of {claim_id} is already {row[target]!r}; pass --force to replace")
            elif values[source]:
                row[target] = values[source]
        merged += 1
    if errors:
        return [dict(row) for row in claim_rows], errors, 0
    return [by_id[row["claim_id"]] for row in claim_rows], errors, merged
