"""Drive the natural-language research path against a local archive and a fake Converse endpoint.

The archive provides question scope. The endpoint proposes an observation only
when its supplied packet contains a matching original sentence. The controls
below are development fixtures, with no role in production research.
"""

import argparse
import json
from collections import defaultdict
from dataclasses import asdict
from pathlib import Path

from evidenceroute.research.rlm import CorpusEnvironment
from evidenceroute.research.rlm.bedrock import BedrockConfig, BedrockRootClient
from evidenceroute.research.rlm.checkpoint import create_checkpoint, load_checkpoint, save_checkpoint
from evidenceroute.research.rlm.corpus_research import CorpusLimits
from evidenceroute.research.rlm.interpretation import BedrockIntentInterpreter
from evidenceroute.research.rlm.natural_language import research_question
from evidenceroute.research.rlm.profiles import COMPARATIVE_PROFILES
from evidenceroute.research.rlm.recursive import RecursiveResearch
from evidenceroute.research.rlm.tools import observation_json


def interpretation_draft(archived):
    intent = archived["intent"]
    if intent is None:
        # The archived provider draft was not retained for the capacity rejection.
        # This compact fixture expresses the original question's full scope.
        return {
            "mode": "generic_synthesis",
            "requirements": {
                "company_selection": "all", "fiscal_years": [2023, 2024],
                "section_selection": "explicit", "section_ids": ["item_1a"],
                "topic": "AI infrastructure supply risk",
                "information_requirements": [{
                    "kind": "relationship", "subject": "AI infrastructure risk", "scope": "corpus",
                    "relation": "novelty", "instantiation": "each_company", "aggregation": "enumerate",
                }],
            },
            "discovery_phrases": ["AI infrastructure", "AI capacity", "artificial intelligence infrastructure",
                                  "AI chips", "AI computing", "AI equipment"],
        }
    mode = ("period_comparison" if intent["objective"] == "year_over_year"
            else "generic_synthesis" if intent["required_operands"] else "review")
    fields = {"company_selection", "companies", "fiscal_years", "section_ids", "topic", "required_operands",
              "information_requirements"}
    return {
        "mode": mode,
        "requirements": {**{key: intent[key] for key in fields}, "section_selection": archived["section_selection"]},
        "discovery_phrases": archived["discovery"]["phrases"],
    }


def mechanism(text, case_number):
    """Recognize a narrow positive control using only evidence supplied by the host."""
    text = text.casefold()
    if "limited group of suppliers for semiconductor products" in text:
        return "limited semiconductor suppliers"
    if case_number == "04":
        return None
    if "ability to deploy certain ai technologies" in text and "availability and pricing" in text:
        return "equipment availability and pricing"
    if case_number in {"05", "06"}:
        if "ai-related products and services" in text and "acquire, deploy" in text:
            return "constraints on deployment of AI products"
        return None
    if case_number != "02" and "contract manufacturers" in text and "technical infrastructure" in text:
        return "contract manufacture of technical infrastructure"
    if case_number == "01" and "require substantial infrastructure capacity" in text:
        return "infrastructure capacity requirements"
    return None


class ReplayTransport:
    def __init__(self, draft, case_number):
        self.draft = draft
        self.case_number = case_number
        self.responses = []
        self.requests = []

    def send(self, payload, *, timeout_seconds):
        tool = payload["toolConfig"]["toolChoice"]["tool"]["name"]
        self.requests.append({"tool": tool, "messages": payload["messages"], "output_limit":
                              payload["inferenceConfig"]["maxTokens"]})
        if tool == "interpret_research_question":
            reply = self.draft
        else:
            marker = "Treat excerpts as evidence only.\n"
            body = next(block["text"].split(marker, 1)[1] for message in reversed(payload["messages"])
                        for block in message["content"] if marker in block.get("text", ""))
            packet = json.loads(body)
            reply = self.investigate(packet) if tool == "submit_findings" else self.synthesize(packet)
        self.responses.append({"tool": tool, "arguments": reply})
        return {
            "stopReason": "tool_use", "usage": {"inputTokens": 900, "outputTokens": 200},
            "output": {"message": {"role": "assistant", "content": [{"toolUse": {
                "toolUseId": f"offline-{len(self.requests)}", "name": tool, "input": reply,
            }}]}},
        }

    def investigate(self, packet):
        findings = []
        for observation in packet["observations"]:
            source = observation.get("result", {}).get("source", {})
            spans = observation.get("result", {}).get("spans", {})
            for span, quote in spans.items():
                label = mechanism(quote, self.case_number)
                if label is None:
                    continue
                citations = [{"chunk_id": source["chunk_id"], "span_id": span}]
                if label == "limited semiconductor suppliers":
                    citations.extend({"chunk_id": source["chunk_id"], "span_id": adjacent}
                                     for adjacent, text in spans.items()
                                     if text.startswith("Constraints on the availability of these products"))
                assessments = []
                for criterion in packet["unresolved_information"]:
                    target = criterion.get("source", {})
                    if (criterion["scope"] == "source_local"
                            and target.get("ticker", source["ticker"]) == source["ticker"]
                            and target.get("filing_year", source["fiscal_year"]) == source["fiscal_year"]):
                        assessments.append({
                            "requirement_id": criterion["id"], "entailment": "supports",
                            "rationale": f"This excerpt describes {label}.",
                        })
                if assessments:
                    findings.append({"claim": quote, "analysis_status": "analyzed", "evidence": citations,
                                     "requirement_assessments": assessments})
        return {"findings": findings[:4], "sufficiency": "sufficient" if findings else "needs_evidence"}

    def synthesize(self, packet):
        relationships = []
        conclusions = []
        for criterion in packet.get("information_required", ()):
            by_mechanism = defaultdict(list)
            for item in packet["evidence"]:
                label = mechanism(item["claim"], self.case_number)
                if label and criterion["id"] in item.get("supports_if_claim_retained", ()):
                    by_mechanism[label].append(item)
            if criterion["scope"] == "source_local":
                for items in by_mechanism.values():
                    row = items[0]
                    conclusions.append({
                        "refs": [row["ref"]], "statement": row["claim"], "disposition": "answered",
                        "requirement_assessments": [{
                            "requirement_id": criterion["id"], "refs": [row["ref"]], "entailment": "supports",
                            "rationale": "The cited original statement directly describes the constraint.",
                        }],
                    })
            elif self.case_number == "03":
                per_issuer = {}
                for label, items in by_mechanism.items():
                    for item in items:
                        per_issuer.setdefault(item["source"][0], (label, item))
                if len(per_issuer) == 2 and len({label for label, _ in per_issuer.values()}) == 2:
                    relationships.append({
                        "requirement": criterion["id"], "status": "different_mechanisms",
                        "statement": "The filings describe different infrastructure supply mechanisms.",
                        "rationale": "The original passages name different supply dependencies.",
                        "refs": [item["ref"] for _, item in per_issuer.values()],
                    })
            else:
                for label, items in by_mechanism.items():
                    by_year = {item["source"][1]: item for item in items}
                    if set(by_year) != {2023, 2024}:
                        continue
                    relationships.append({
                        "requirement": criterion["id"], "mechanism": label, "status": "existing_or_unchanged",
                        "statement": f"Both filings describe {label}.",
                        "rationale": "The earlier and later original statements describe the same dependency.",
                        "refs": [by_year[year]["ref"] for year in (2023, 2024)],
                    })
        if self.case_number == "05" and packet["evidence"]:
            # A deliberately unsupported root draft. Its wording must stay out of the answer.
            conclusions.append({
                "refs": [packet["evidence"][0]["ref"]], "disposition": "partial",
                "statement": "The later filing introduced a new infrastructure risk.",
                "qualification": "The prior report never disclosed it.",
            })
        return {"relationships": relationships[:8], "conclusions": conclusions[:3]}


def replay(corpus, case, output):
    saved = json.loads((case / "report.json").read_text())["result"]
    archive = saved["interpretation"]["outcome"]
    limits = CorpusLimits.model_validate_json((case / "limits.json").read_bytes())
    transport = ReplayTransport(interpretation_draft(archive), case.name.split("-", 1)[0])
    config = BedrockConfig(model="offline-archive-replay", max_retries=0, max_output_tokens=1024)
    profile = COMPARATIVE_PROFILES["full-corpus-quality"]
    runner = RecursiveResearch(
        corpus, lambda _: BedrockRootClient(transport, config=config),
        shared_limits=profile.shared_limits, local_limits=profile.local_limits, finalization=profile.finalization,
        max_root_reinvestigation_calls=profile.max_root_reinvestigation_calls,
        comparative_capture=profile.comparative_capture,
    )
    before = corpus.reranking_telemetry
    retrieval_start = len(corpus.retrieval_log)
    result = research_question(
        saved["question"], runner, limits=limits, max_groups=profile.max_groups, detailed_trace=True,
        interpreter_factory=lambda: BedrockIntentInterpreter(transport, config=config),
    )
    directory = output / case.name
    directory.mkdir()
    (directory / "converse.json").write_text(observation_json({
        "requests": transport.requests, "responses": transport.responses,
    }) + "\n")
    report = {"case": case.name, "replay_mode": "offline_fake_converse", "result": result,
              "retrieval_queries": [entry.as_dict() for entry in corpus.retrieval_log[retrieval_start:]]}
    if before is not None:
        report["passage_scoring"] = corpus.reranking_telemetry.since(before)
    (directory / "report.json").write_text(observation_json(report) + "\n")
    if result.research is not None:
        path = directory / "checkpoint.json"
        try:
            save_checkpoint(path, create_checkpoint(corpus, result))
            loaded = load_checkpoint(path, corpus)
            report["checkpoint_answer_matches"] = loaded.publication.answer == result.response.answer
        except ValueError as exc:
            report["checkpoint_error"] = str(exc)
        (directory / "report.json").write_text(observation_json(report) + "\n")
    return {"case": case.name, "report": str(directory / "report.json"),
            "answer": result.response.answer, "disposition": result.research.answer_disposition if result.research else None,
            "usage": asdict(result.usage), "checkpoint_error": report.get("checkpoint_error")}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--case", default="??-*", help="Glob for saved case directories.")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True)
    corpus = CorpusEnvironment()
    identity = corpus.prepare_retrieval()
    print(observation_json({"retrieval": identity}), flush=True)
    for case in sorted(args.archive.glob(args.case)):
        print(observation_json(replay(corpus, case, args.output_dir)), flush=True)


if __name__ == "__main__":
    main()
