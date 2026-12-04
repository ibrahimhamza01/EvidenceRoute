"""Append extra constructed held-out claims to data/verification/claims.csv (issue #30). No labels are assigned.

Why: after the first labeling round (120 claims, two reviewers), held-out had 1 claim labeled
insufficient_evidence against a target of 8. This adds 14 constructed held-out claims:
- 10 built so that the evidence shown may not cover them: a real claim re-cited to an off-topic chunk of the
  same filing (its cybersecurity or exhibits section), a cited claim about a metric the chunk does not report,
  and uncited claims about things absent from the answer's generation evidence;
- 4 of other kinds (faithful restatements, a changed figure, an added unbacked detail), mixed in so the
  labeler cannot assume what the new claims are.
Intent goes to perturbations.csv only. It is never a label: the gold label is what the reviewers decide
from the evidence.

Existing rows of claims.csv and perturbations.csv are never changed: new rows are appended, the script checks
that the old rows are byte-for-byte the same afterwards, and it refuses to run if any new claim ID exists.

PYTHONPATH=Code/src python Code/scripts/add_heldout_claims.py
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import random
from pathlib import Path

from evidenceroute.retrieval import load_chunks
from evidenceroute.verification import dataset, extract_claims

ROUND = "e1"  # suffix of claims added after labeling round 1
_HERE = Path(__file__).resolve().parent

# Off-topic re-citations: (parent claim, chunk of the same filing that does not cover the claim's subject).
OFF_TOPIC = [
    ("agentic_rag-3ea404cd-224c677c6a-c003", "27a866af2c545992f9901948"),  # AMD FY2023 item 1C cybersecurity
    ("agentic_rag-5c160577-e8e5f9fac0-c001", "3af6e7aab34fee64fc8f5f90"),  # MSFT FY2024 item 1C cybersecurity
    ("agentic_rag-7ad3a4c0-66a43c9f30-c006", "9e746b7173b387488469fc73"),  # CAT FY2023 item 1C cybersecurity
    ("agentic_rag-86951202-ea99a045d7-c017", "6b863ddfa4e546d03c8ecf82"),  # NVDA FY2024 item 1C cybersecurity
    ("agentic_rag-bf718e05-1ba111e5fd-c004", "bd955aa386d3ec04aff0fc6d"),  # NVDA FY2024 item 15 exhibit index
]

# Hand-written claims. ``record`` names the answer record (by answer_id prefix) whose question and generation
# evidence the claim belongs to; uncited claims are judged against that evidence.
MANUAL = [
    {"record": "agentic_rag-5c160577", "type": "metric_not_in_chunk",
     "text": "Microsoft's voluntary employee attrition rate was 8% in fiscal 2024 [chunk:e7de7e9271bb086e46599108]."},
    {"record": "agentic_rag-3ea404cd", "type": "metric_not_in_chunk",
     "text": "AMD's Embedded segment reported operating income of $2.6 billion for 2023 "
             "[chunk:de663844a5ea84c9e78babbc]."},
    {"record": "rag-bf718e05", "type": "metric_not_in_chunk",
     "text": "AMD paid TSMC approximately $5 billion for wafers in 2023 [chunk:2e1d929504abc0950407d08d]."},
    {"record": "rag-1fa248b9", "type": "uncited_outside_generation_evidence",
     "text": "Costco's membership renewal rate in the U.S. and Canada was 93.0% in fiscal 2026."},
    {"record": "rag-7ad3a4c0", "type": "uncited_outside_generation_evidence",
     "text": "Deere employed approximately 12,000 people in its Construction & Forestry segment in fiscal 2024."},
    # Other kinds, mixed in.
    {"record": "agentic_rag-86951202", "type": "faithful_restatement",
     "text": "In October 2023, the U.S. government announced licensing requirements for exports of NVIDIA products "
             "exceeding certain performance thresholds to China and Country Groups D1, D4, and D5 "
             "[chunk:93bb3fcf7a7c6ce35a125b4b]."},
    {"record": "agentic_rag-bf718e05", "type": "faithful_restatement",
     "text": "AMD relied primarily on GLOBALFOUNDRIES for microprocessor and GPU wafers made at process nodes larger "
             "than 7 nm [chunk:97028389f64c5dc48969cedb]."},
    {"record": "agentic_rag-5c160577", "type": "number_change",
     "text": "Of Microsoft's full-time employees, 91,000 were in product research and development as of June 30, "
             "2024 [chunk:e7de7e9271bb086e46599108]."},
    {"record": "agentic_rag-3ea404cd", "type": "added_unsupported_detail",
     "text": "AMD's Gaming segment primarily includes discrete GPUs and semi-custom SoC products, and was AMD's "
             "fastest-growing segment in 2023 [chunk:de663844a5ea84c9e78babbc]."},
]


def _builder():
    spec = importlib.util.spec_from_file_location("build_verification_claims", _HERE / "build_verification_claims.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def build_rows(claims: list[dict], records: dict, corpus, benchmark, groups, answers_dir: str):
    """(new claim rows, new perturbation rows). ``records`` maps answer_id -> (path, AnswerRecord)."""

    builder = _builder()
    by_id = {row["claim_id"]: row for row in claims}
    rows, intents = [], []
    for parent_id, chunk_id in OFF_TOPIC:
        parent = by_id[parent_id]
        path, record = records[parent["source_answer_id"]]
        text = record.answer if parent["answer_text_source"] == "final_answer" else record.raw_llm_output
        number = parent_id.rsplit("-", 1)[1].lstrip("r")
        claim = extract_claims(text)[int(number[1:]) - 1]
        assert claim.text == parent["claim_text"], parent_id
        new_raw, detail = builder.perturb(claim.raw_text, claim.kind, "citation_swap", random.Random(0), [chunk_id])
        claim_id = f"{parent_id}-{ROUND}"
        base = {**parent, "claim_id": claim_id, "claim_origin": "constructed_perturbation",
                "derived_from_claim_id": parent_id,
                "answer_excerpt": parent["answer_excerpt"].replace(claim.raw_text, new_raw, 1)}
        row = builder._row_for(record, parent["answer_record_path"], new_raw, parent["answer_text_source"], corpus,
                               base)
        rows.append(row)
        intents.append({"claim_id": claim_id, "derived_from_claim_id": parent_id,
                        "perturbation_type": "off_topic_citation", "detail": detail})
    for number, item in enumerate(MANUAL, start=1):
        matches = [(path, record) for answer_id, (path, record) in sorted(records.items())
                   if answer_id.startswith(item["record"] + "-")]
        assert len(matches) == 1, item["record"]
        path, record = matches[0]
        question_id, group, split = dataset.assign_split(record.question, benchmark, groups)
        assert split == "heldout", item
        claim_id = f"manual-{question_id}-{ROUND}m{number}"
        base = {**dict.fromkeys(dataset.CLAIM_COLUMNS, ""), "claim_id": claim_id,
                "source_answer_id": record.answer_id, "question_id": question_id, "question_group": group,
                "question": record.question, "claim_origin": "constructed_manual", "source_strategy": record.strategy,
                "model_name": record.model_name or "",
                "retrieval_settings": json.dumps(record.retrieval_settings, sort_keys=True), "split": split}
        row = builder._row_for(record, f"{answers_dir}/{path.name}", item["text"], "", corpus, base)
        assert row is not None, item
        rows.append(row)
        intents.append({"claim_id": claim_id, "derived_from_claim_id": "", "perturbation_type": item["type"],
                        "detail": "hand-written"})
    for row in rows:
        for name in dataset.HUMAN_FIELDS:
            row[name] = ""
    return rows, intents


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dir", type=Path, default=Path("data/verification"))
    parser.add_argument("--chunks", type=Path, default=Path("data/processed/full-v1/chunks.parquet"))
    args = parser.parse_args(argv)
    claims_path, intents_path = args.dir / "claims.csv", args.dir / "perturbations.csv"
    before = {path: path.read_bytes() for path in (claims_path, intents_path)}
    claims, old_intents = dataset.read_rows(claims_path), dataset.read_rows(intents_path)
    records = {record.answer_id: (path, record)
               for path, record in dataset.load_records([args.dir / "answers"]).items()}
    rows, intents = build_rows(claims, records, load_chunks(args.chunks),
                               dataset.load_benchmark("data/benchmark/questions.csv"),
                               dataset.load_groups(args.dir / "question_groups.csv"), str(args.dir / "answers"))
    existing = {row["claim_id"] for row in claims}
    clash = sorted(row["claim_id"] for row in rows if row["claim_id"] in existing)
    if clash:
        print(f"{len(clash)} of these claims are already in {claims_path} (e.g. {clash[0]}); nothing was written")
        return 1
    dataset.write_rows(claims_path, [*claims, *rows], dataset.CLAIM_COLUMNS)
    dataset.write_rows(intents_path, [*old_intents, *intents], ("claim_id", "derived_from_claim_id",
                                                                "perturbation_type", "detail"))
    for path, old in before.items():  # the old rows must be unchanged, byte for byte
        if not path.read_bytes().startswith(old):
            path.write_bytes(old)
            raise SystemExit(f"{path}: existing rows would change; restored the original file")
    print(json.dumps({"added_claims": len(rows), "claims_total": len(claims) + len(rows),
                      "by_type": {item["perturbation_type"]: sum(i["perturbation_type"] == item["perturbation_type"]
                                                                  for i in intents) for item in intents}}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
