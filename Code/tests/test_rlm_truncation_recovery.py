"""Provider truncation, root-recovery selection, and checkpoint accounting.

The scripted model is a fake Bedrock Converse transport. Responses go through
BedrockRootClient, including a first reply with stopReason max_tokens.
"""

import csv
import json
import re

from evidenceroute.ingestion.processor import chunk_sections, write_parquet
from evidenceroute.schemas import Filing, Section
from evidenceroute.research.rlm import CorpusEnvironment
from evidenceroute.research.rlm.bedrock import BedrockConfig, BedrockRootClient
from evidenceroute.research.rlm.budget import SharedLimits
from evidenceroute.research.rlm.checkpoint import create_checkpoint, load_checkpoint, save_checkpoint
from evidenceroute.research.rlm.controller import RootLimits
from evidenceroute.research.rlm.coordination import _recovery_pair
from evidenceroute.research.rlm.corpus_research import CorpusLimits, execute_corpus_research
from evidenceroute.research.rlm.coverage import SectionTarget
from evidenceroute.research.rlm.discovery import DiscoverySpec
from evidenceroute.research.rlm.obligations import InformationSlot
from evidenceroute.research.rlm.planning import InformationRequirement, ResearchIntent, resolve_research_plan
from evidenceroute.research.rlm.recursive import RecursiveResearch
from evidenceroute.research.rlm.synthesis import SourceOperand


FY2023_LEVEL = (
    "Gaming net revenue of $6.2 billion in 2023 decreased by 9%, compared to net revenue of $6.8 billion in 2022."
)
FY2023_REASON = "The decrease in net revenue was primarily due to lower semi-custom product revenue."
FY2024_LEVEL = "Gaming net revenue of $2.6 billion decreased by 58% compared to $6.2 billion in 2023."
FY2024_REASON = "The decrease in net revenue was primarily due to lower semi-custom product revenue."
CUSTOMER = "Sales to one customer consisted of Gaming product sales. Customer concentration remained elevated."
HARBOR_A = "Harbor fee revenue was $4 million for the year ended December 31, 2024."
HARBOR_B = "Harbor fee revenue was $9 million for the year ended December 31, 2024."


def _filing(ticker, name, cik, year, sections):
    accession = f"{cik}-{year % 100}-000001"
    document = f"{cik}_{accession}"
    url = f"https://www.sec.gov/Archives/edgar/data/{int(cik)}/{accession.replace('-', '')}/report.htm"
    filing = Filing(
        document_id=document, company_name=name, ticker=ticker, cik=cik, accession_number=accession,
        form_type="10-K", fiscal_year=year, report_period_end=f"{year}-12-31", filing_date=f"{year + 1}-02-01",
        primary_document="report.htm", source_url=url,
    )
    built = [Section(document_id=document, section_id=section_id, section_name=section_id, text=text, source_url=url)
             for section_id, text in sections]
    return filing, built


def _corpus(tmp_path, filings):
    tmp_path.mkdir(parents=True, exist_ok=True)
    sections, chunks = [], []
    for filing, built in filings:
        sections.extend(built)
        chunks.extend(chunk_sections(built, filing))
    manifest = tmp_path / "filings_manifest.csv"
    with manifest.open("w", newline="") as handle:
        rows = [item.model_dump(mode="json", exclude_none=True) for item, _sections in filings]
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    write_parquet(sections, chunks, tmp_path)
    return CorpusEnvironment(manifest_path=manifest, processed_dir=tmp_path)


def _revenue_corpus(tmp_path, *, item_1=False):
    filings = []
    for year, text in (
        (2023, " ".join(f"Operating note {i}." for i in range(8)) + " " + FY2023_LEVEL + " " + FY2023_REASON),
        (2024, FY2024_LEVEL + " " + FY2024_REASON),
    ):
        sections = [("item_7", text)]
        if item_1:
            sections.insert(0, ("item_1", CUSTOMER))
        filings.append(_filing("NWRD", "Northwind", "0000000001", year, sections))
    return _corpus(tmp_path, filings)


def _harbor_corpus(tmp_path):
    return _corpus(tmp_path, [
        _filing("HARB", "Harbor", "0000000002", 2024, [("item_7", HARBOR_A)]),
        _filing("PIER", "Pier", "0000000003", 2024, [("item_7", HARBOR_B)]),
    ])


def _limits():
    return (
        SharedLimits(max_depth=2, max_delegations=4, max_partitions=8, max_provider_attempts=14,
                     max_corpus_attempts=16, max_reported_tokens=80_000),
        RootLimits(max_iterations=8, max_tool_calls=8, max_response_bytes=6000, deadline_seconds=30),
        CorpusLimits(max_batches=1, max_provider_attempts=14, max_reported_tokens=80_000, max_corpus_attempts=16,
                     max_delegations=4, max_partitions=8, deadline_seconds=60),
    )


class ConverseTransport:
    """Fake Converse endpoint. The first analysis reply is truncated at 1024 tokens."""

    def __init__(self, mode):
        self.mode = mode
        self.requests = []
        self.responses = []
        self._ident = 0

    def send(self, payload, *, timeout_seconds):
        self.requests.append(json.loads(json.dumps(payload)))
        name = payload["toolConfig"]["toolChoice"]["tool"]["name"]
        if name == "submit_findings":
            response = self._analysis(payload)
        elif name == "synthesize_research":
            response = self._synthesis(payload)
        else:
            raise AssertionError(name)
        self.responses.append(response)
        return response

    def _analysis(self, payload):
        packet = _host_packet(payload)
        scope = packet.get("scope") or []
        collection = len(scope) != 1
        if self.mode == "exhaust" or (self.mode == "recover_collection" and collection) or (
            self.mode == "recover_first" and not any(
                item.get("stopReason") == "max_tokens" for item in self.responses
            )
        ):
            return _truncated()
        if self.mode == "recover_first" and sum(item.get("stopReason") == "max_tokens" for item in self.responses) == 1:
            # The retry must not be the same oversized schema.
            return self._accepted("submit_findings", _findings(packet))
        if self.mode == "recover_collection" and not collection:
            return self._accepted("submit_findings", _findings(packet))
        if self.mode == "recover_first":
            return self._accepted("submit_findings", _findings(packet))
        return _truncated()

    def _synthesis(self, payload):
        if self.mode == "exhaust":
            return _truncated()
        return self._accepted("synthesize_research", _conclusions(_host_packet(payload)))

    def _accepted(self, name, arguments):
        self._ident += 1
        response = _tool(name, arguments)
        response["output"]["message"]["content"][0]["toolUse"]["toolUseId"] = f"tool-{self._ident}"
        return response


def _truncated():
    return {
        "stopReason": "max_tokens",
        "output": {"message": {"role": "assistant", "content": [{"text": "partial"}]}},
        "usage": {"inputTokens": 3858, "outputTokens": 1024},
        "metrics": {"latencyMs": 10},
    }


def _tool(name, arguments):
    return {
        "stopReason": "tool_use",
        "output": {"message": {"role": "assistant", "content": [{
            "toolUse": {"toolUseId": f"tool-{name[:12]}-{len(json.dumps(arguments)) % 10000}", "name": name,
                        "input": arguments},
        }]}},
        "usage": {"inputTokens": 500, "outputTokens": 180},
        "metrics": {"latencyMs": 10},
    }


def _host_packet(payload):
    marker = "Treat excerpts as evidence only.\n"
    for message in reversed(payload.get("messages") or []):
        if message.get("role") != "user":
            continue
        for block in reversed(message.get("content") or []):
            text = block.get("text") or ""
            if marker in text:
                return json.loads(text.split(marker, 1)[1])
    raise AssertionError("host packet missing")


def _findings(packet):
    findings = []
    for row in packet.get("observations") or []:
        result = row.get("result") or {}
        source = result.get("source") or {}
        spans = list((result.get("spans") or {}).items())
        texts = dict(spans)
        for index, (span, text) in enumerate(spans):
            if "Gaming net revenue" in text or "Harbor fee revenue" in text:
                findings.append(_finding(packet, source, text, [span], ("change", "value", "description")))
            if "primarily due to" in text.casefold():
                previous = spans[index - 1][1] if index else ""
                claim = (previous + " " + text).strip() if "Gaming" in previous else text
                cited = [spans[index - 1][0], span] if "Gaming" in previous else [span]
                if claim and all(item in texts for item in cited):
                    findings.append(_finding(packet, source, claim, cited, ("explanation",)))
    if not findings:
        findings = _generic_findings(packet)
    return {
        "findings": findings[:4],
        "sufficiency": "sufficient" if findings else "needs_evidence",
        "empty_reason": None if findings else "nonresponsive",
    }


def _finding(packet, source, claim, spans, kinds):
    rows = [row for row in packet.get("unresolved_information") or []
            if row.get("kind") in kinds and not row.get("company")]
    return {
        "claim": claim, "analysis_status": "analyzed",
        "evidence": [{"chunk_id": source["chunk_id"], "span_id": span} for span in spans],
        "requirement_assessments": [
            {"requirement_id": row["id"], "entailment": "supports",
             "rationale": "The supplied passage states this component."}
            for row in rows
        ],
    }


def _generic_findings(packet):
    findings = []
    for row in packet.get("observations") or []:
        result = row.get("result") or {}
        source = result.get("source") or {}
        for span, text in (result.get("spans") or {}).items():
            matched = [item for item in packet.get("unresolved_information") or []
                       if not item.get("dependency_of") and not item.get("company")
                       and _overlaps(item.get("subject", ""), text)]
            if not matched or "chunk_id" not in source:
                continue
            findings.append({
                "claim": text, "analysis_status": "analyzed",
                "evidence": [{"chunk_id": source["chunk_id"], "span_id": span}],
                "requirement_assessments": [
                    {"requirement_id": item["id"], "entailment": "supports",
                     "rationale": "The supplied passage states this component."}
                    for item in matched[:4]
                ],
            })
    return findings


def _overlaps(subject, text):
    words = {word for word in re.findall(r"[a-z]{4,}", subject.casefold())}
    haystack = text.casefold()
    return bool(words) and any(word in haystack for word in words)


def _conclusions(packet):
    conclusions = []
    evidence = packet.get("evidence") or []
    for row in packet.get("information_required") or []:
        matches = [item for item in evidence if row["id"] in (item.get("supports_if_claim_retained") or [])]
        if row.get("kind") == "change" and not matches:
            matches = [item for item in evidence if str(item.get("claim", "")).startswith("Gaming net revenue")]
        if not matches:
            continue
        statement = " ".join(item["claim"] for item in matches)
        if row.get("kind") == "change" and "2024" not in statement:
            statement += " The 2024 annual report states the later amount."
        conclusions.append({
            "refs": [item["ref"] for item in matches], "statement": statement[:1100], "disposition": "answered",
            "requirement_assessments": [{
                "requirement_id": row["id"], "refs": [item["ref"] for item in matches],
                "entailment": "supports", "rationale": "The cited passage states this requested component.",
                "answer": statement[:1100],
            }],
        })
    return {"conclusions": conclusions[:3]}


def _run(tmp_path, corpus, intent, phrases, mode, *, max_groups=1):
    plan = resolve_research_plan(intent, corpus)
    shared, local, limits = _limits()
    transport = ConverseTransport(mode)
    runner = RecursiveResearch(
        corpus, lambda _invocation: BedrockRootClient(
            transport, config=BedrockConfig(model="offline", max_retries=0, max_output_tokens=1024),
        ),
        shared_limits=shared, local_limits=local,
    )
    result = execute_corpus_research(
        plan, runner, max_groups=max_groups, detailed_trace=True,
        discovery=DiscoverySpec.from_intent(intent, phrases), limits=limits,
    )
    return result, transport


def _reconciles(result):
    synthesis = result.synthesis_usage
    for field in ("provider_attempts", "reported_tokens", "corpus_attempts", "finding_submission_attempts"):
        extra = getattr(synthesis, field) if synthesis is not None else 0
        assert getattr(result.usage, field) == sum(getattr(batch.usage, field) for batch in result.batches) + extra


def _local_operations(result):
    counts = []
    for diagnostic in result.diagnostics:
        count = 0
        for decision in diagnostic["decisions"]:
            for operation in decision["operations"]:
                if operation["tool"] in {"get_spans", "submit_findings"} and not operation.get("reused_evidence"):
                    count += 1
        counts.append(count)
    return counts


def _span_text(payload):
    packet = _host_packet(payload)
    return " ".join(
        text for row in packet.get("observations") or []
        for text in ((row.get("result") or {}).get("spans") or {}).values()
    )


def test_recovery_selection_keeps_the_delivered_passage():
    business = SectionTarget("fy2023", "item_1")
    filing = SectionTarget("fy2023", "item_7")
    slot = InformationSlot(
        InformationRequirement(kind="explanation", subject="Gaming segment revenue change", periods=("2023",),
                               scope="source_local"),
        (business, filing), SourceOperand(ticker="NWRD", filing_year=2023, section_id=None),
        check_argument_role=True,
    )
    runner = type("Runner", (), {})()
    runner.corpus = type("Corpus", (), {
        "get_filing": staticmethod(lambda _document: type("Filing", (), {"fiscal_year": 2023})()),
        "get_chunk": staticmethod(lambda _chunk: type("Chunk", (), {"text": CUSTOMER})()),
    })()
    runner._delivered_windows = {filing: [("chunk", "10:20", FY2023_LEVEL + " " + FY2023_REASON)]}
    runner._ledger = type("Ledger", (), {"retrieved": {business: {"other"}}})()
    pair, why = _recovery_pair(runner, slot)
    assert pair == filing
    assert "passage" in why


def test_truncated_output_recovers_both_filing_windows(tmp_path, monkeypatch):
    monkeypatch.setenv("EVIDENCEROUTE_RLM_TRACE", "1")
    monkeypatch.setenv("EVIDENCEROUTE_RLM_TRACE_DIR", str(tmp_path / "traces"))
    corpus = _revenue_corpus(tmp_path)
    question = "How did Northwind's Gaming segment revenue change from 2023 to 2024, and what reason did Northwind give in each annual report?"
    intent = ResearchIntent(
        company_selection="explicit", companies=("NWRD",), fiscal_years=(2023, 2024), section_ids=("item_7",),
        objective="year_over_year", topic="Gaming segment revenue", comprehensive=False, inferred_fields=(),
        question=question, information_requirements=(
            InformationRequirement(kind="change", subject="Gaming segment revenue", periods=("2023", "2024"),
                                   scope="derived"),
            InformationRequirement(kind="explanation", subject="Gaming segment revenue change", periods=("2024",),
                                   scope="source_local"),
        ),
    )
    result, transport = _run(tmp_path, corpus, intent, ("gaming", "revenue", "semi-custom"), "recover_first")
    analysis = [payload for payload in transport.requests
                if payload["toolConfig"]["toolChoice"]["tool"]["name"] == "submit_findings"]
    assert transport.responses[0]["stopReason"] == "max_tokens"
    assert transport.responses[0]["usage"]["outputTokens"] == 1024
    assert analysis[0]["inferenceConfig"]["maxTokens"] == 1024
    first_schema = analysis[0]["toolConfig"]["tools"][0]["toolSpec"]["inputSchema"]["json"]
    second_schema = analysis[1]["toolConfig"]["tools"][0]["toolSpec"]["inputSchema"]["json"]
    assert "assessments" in first_schema["properties"]
    fewer_windows = len((_host_packet(analysis[1]).get("observations") or [])) < len(
        _host_packet(analysis[0]).get("observations") or []
    )
    compact = "assessments" not in second_schema["properties"] and second_schema["properties"]["findings"]["maxItems"] == 2
    assert fewer_windows or compact
    assert analysis[0]["messages"] != analysis[1]["messages"] or analysis[0]["toolConfig"] != analysis[1]["toolConfig"]
    delivered = " ".join(_span_text(payload) for payload in analysis)
    assert FY2023_LEVEL in delivered and FY2023_REASON in delivered
    assert FY2024_LEVEL in delivered and FY2024_REASON in delivered
    attempts = [attempt for diagnostic in result.diagnostics for decision in diagnostic["decisions"]
                for attempt in decision["attempts"]]
    truncated = [item for item in attempts if item["error"] == "truncated_response"]
    assert truncated and truncated[0]["stop_reason"] == "max_tokens"
    assert truncated[0]["output_cap"] == 1024 and truncated[0]["output_tokens"] == 1024
    assert all(node.stop_reason != "model_error" for node in result.coverage.invocations)
    assert any(item["error"] is None and item["stop_reason"] == "tool_use" for item in attempts)
    assert "2.6 billion" in result.answer and "semi-custom" in result.answer
    assert result.answer_disposition == "answered", result.answer
    assert "Calculation rejected" not in result.answer
    assert all(row.gap is None for row in result.synthesis.information)
    assert {item.fiscal_year for item in result.answer_citations} >= {2023, 2024}
    assert result.usage.provider_attempts == len(transport.requests)
    assert result.usage.provider_attempts <= 14
    assert result.usage.reported_tokens <= 80_000
    assert result.usage.corpus_attempts <= 16
    assert result.usage.elapsed_seconds <= 60
    assert all(count <= 8 for count in _local_operations(result))
    _reconciles(result)
    events = [json.loads(line) for line in (tmp_path / "traces" / "research-trace.jsonl").read_text().splitlines()]
    statuses = [item for item in events if item["stage"] == "provider_result"]
    assert any(item["structured_output"] == "truncated" and item["output_tokens"] == 1024 for item in statuses)
    assert any(item["structured_output"] == "decoded" for item in statuses)
    assert any(item["stage"] == "validation_result" and item.get("accepted_findings", 0) > 0 for item in events)
    assert all("authorization" not in json.dumps(item).casefold() for item in events)
    checkpoint = create_checkpoint(corpus, result)
    path = tmp_path / "checkpoint.json"
    save_checkpoint(path, checkpoint)
    loaded = load_checkpoint(path, corpus)
    assert loaded.runs[0].usage.finding_submission_attempts == result.usage.finding_submission_attempts
    assert loaded.execution_status == checkpoint.execution_status


def test_root_recovery_reanalyzes_the_responsive_section(tmp_path):
    corpus = _revenue_corpus(tmp_path / "corpus", item_1=True)
    question = "How did Northwind's Gaming segment revenue change from 2023 to 2024, and what reason did Northwind give in each annual report?"
    intent = ResearchIntent(
        company_selection="explicit", companies=("NWRD",), fiscal_years=(2023, 2024),
        section_ids=("item_1", "item_7"), objective="year_over_year", topic="Gaming segment revenue",
        comprehensive=False, inferred_fields=(), question=question, information_requirements=(
            InformationRequirement(kind="change", subject="Gaming segment revenue", periods=("2023", "2024"),
                                   scope="derived"),
            InformationRequirement(kind="explanation", subject="Gaming segment revenue change", periods=("2024",),
                                   scope="source_local"),
        ),
    )
    result, transport = _run(tmp_path, corpus, intent, ("gaming", "revenue", "semi-custom", "customer"),
                             "recover_collection")
    single = [payload for payload in transport.requests
              if payload["toolConfig"]["toolChoice"]["tool"]["name"] == "submit_findings"
              and len(_host_packet(payload).get("scope") or []) == 1]
    assert single, "root recovery did not request a focused section"
    focused = _span_text(single[0])
    assert "Gaming net revenue" in focused
    assert "Customer concentration" not in focused
    assert result.synthesis_usage is not None
    assert result.synthesis_usage.finding_submission_attempts >= 1
    assert result.synthesis_diagnostics
    assert any(decision["attempts"] for decision in result.synthesis_diagnostics)
    _reconciles(result)
    assert result.usage.provider_attempts == len(transport.requests)
    assert all(count <= 8 for count in _local_operations(result))
    assert all(node.stop_reason != "model_error" for node in result.coverage.invocations)
    checkpoint = create_checkpoint(corpus, result)
    path = tmp_path / "recovery.json"
    save_checkpoint(path, checkpoint)
    loaded = load_checkpoint(path, corpus)
    assert loaded.runs[0].usage.finding_submission_attempts == (
        sum(batch.usage.finding_submission_attempts for batch in loaded.runs[0].batches)
        + loaded.runs[0].synthesis_usage.finding_submission_attempts
    )


def test_exhausted_truncation_checkpoints_an_incomplete_run(tmp_path, monkeypatch):
    monkeypatch.setenv("EVIDENCEROUTE_RLM_TRACE", "1")
    monkeypatch.setenv("EVIDENCEROUTE_RLM_TRACE_DIR", str(tmp_path / "traces"))
    corpus = _revenue_corpus(tmp_path / "corpus")
    question = "How did Northwind's Gaming segment revenue change from 2023 to 2024, and what reason did Northwind give in each annual report?"
    intent = ResearchIntent(
        company_selection="explicit", companies=("NWRD",), fiscal_years=(2023, 2024), section_ids=("item_7",),
        objective="year_over_year", topic="Gaming segment revenue", comprehensive=False, inferred_fields=(),
        question=question, information_requirements=(
            InformationRequirement(kind="change", subject="Gaming segment revenue", periods=("2023", "2024"),
                                   scope="derived"),
            InformationRequirement(kind="explanation", subject="Gaming segment revenue change", periods=("2024",),
                                   scope="source_local"),
        ),
    )
    result, transport = _run(tmp_path, corpus, intent, ("gaming", "revenue", "semi-custom"), "exhaust")
    assert transport.responses[0]["stopReason"] == "max_tokens"
    assert len(transport.requests) > 1
    schemas = [payload["toolConfig"]["tools"][0]["toolSpec"]["inputSchema"]["json"]
               for payload in transport.requests
               if payload["toolConfig"]["toolChoice"]["tool"]["name"] == "submit_findings"]
    assert "assessments" in schemas[0]["properties"]
    assert any("assessments" not in item["properties"] for item in schemas[1:])
    assert all(node.stop_reason != "model_error" for node in result.coverage.invocations)
    assert result.answer_disposition != "answered"
    assert result.execution_status == "incomplete"
    assert result.usage.provider_attempts == len(transport.requests)
    _reconciles(result)
    checkpoint = create_checkpoint(corpus, result)
    path = tmp_path / "incomplete.json"
    save_checkpoint(path, checkpoint)
    loaded = load_checkpoint(path, corpus)
    assert loaded.execution_status == "incomplete"
    events = [json.loads(line) for line in (tmp_path / "traces" / "research-trace.jsonl").read_text().splitlines()]
    assert any(item["stage"] == "checkpoint" and item["valid"] is True for item in events)
    assert any(item["stage"] == "recovery_decision" for item in events)


def test_unrelated_sources_recover_from_an_oversized_response(tmp_path):
    corpus = _harbor_corpus(tmp_path)
    question = "What harbor fee revenue did each company report for 2024?"
    intent = ResearchIntent(
        company_selection="explicit", companies=("HARB", "PIER"), fiscal_years=(2024,), section_ids=("item_7",),
        objective="review", topic="harbor fee revenue", comprehensive=False, inferred_fields=(),
        question=question, information_requirements=(
            InformationRequirement(kind="value", subject="harbor fee revenue", periods=("2024",), scope="source_local"),
        ),
    )
    result, transport = _run(tmp_path, corpus, intent, ("harbor", "fee", "revenue"), "recover_first", max_groups=2)
    assert transport.responses[0]["stopReason"] == "max_tokens"
    assert transport.responses[0]["usage"]["outputTokens"] == 1024
    assert any(item["stopReason"] == "tool_use" for item in transport.responses[1:])
    delivered = " ".join(
        _span_text(payload) for payload in transport.requests
        if payload["toolConfig"]["toolChoice"]["tool"]["name"] == "submit_findings"
    )
    assert HARBOR_A in delivered and HARBOR_B in delivered
    assert all(node.stop_reason != "model_error" for node in result.coverage.invocations)
    assert result.usage.provider_attempts == len(transport.requests)
    assert result.usage.provider_attempts <= 14 and result.usage.corpus_attempts <= 16
    assert all(count <= 8 for count in _local_operations(result))
    _reconciles(result)
    retained = " ".join(finding.claim for finding in (
        *result.root_findings, *result.acknowledged_child_findings, *result.root_selected_inherited_findings,
    ))
    assert "$4 million" in retained or "$4 million" in result.answer
    assert "$9 million" in retained or "$9 million" in result.answer
