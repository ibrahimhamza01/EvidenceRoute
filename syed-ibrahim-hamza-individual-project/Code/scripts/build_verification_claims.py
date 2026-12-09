"""Build data/verification/claims.csv for human labeling (issue #30). No labels are assigned here.

Deterministic (seeded). Steps:
1. Candidate claims from live answer records (``dataset.candidate_rows``).
2. Selection filters: drop process notes about the research run or the evidence packet, lead-ins ending in ":",
   fragments under 4 words, prose sentences without end punctuation (title-like fragments), and claims that
   open with a reference to an earlier sentence ("This", "These", "It", ...), because claims are labeled
   without the surrounding answer. Within a question group, a claim (near-)identical to one already kept is
   dropped (``near_duplicate``).
3. Dev: cited claims from the RLM records, plus at most 2 uncited factual claims from records whose generation
   evidence is known. Held-out: cited and uncited claims from the held-out captures. Seeded picks, taken
   round-robin across question groups so no group dominates.
4. Constructed claims: rule-based perturbations of selected claims (same split as the parent) and a few
   hand-written claims. Their intended type goes to perturbations.csv, which the labeling sheet never shows.
5. Copy the answer records that selected claims use into data/verification/answers/.

PYTHONPATH=Code/src python Code/scripts/build_verification_claims.py --answers ~/er-verification-runs/answers
"""

from __future__ import annotations

import argparse
import json
import random
import re
import shutil
from collections import defaultdict
from pathlib import Path

from evidenceroute.retrieval import load_chunks
from evidenceroute.verification import dataset, extract_claims
from evidenceroute.verification.extract import split_answer
from evidenceroute.verification.verifier import assess_claims

SEED = 30
DEV_GENERATED, DEV_CONSTRUCTED = 50, 30
HELDOUT_GENERATED, HELDOUT_CONSTRUCTED = 24, 16
PERTURBATION_COLUMNS = ("claim_id", "derived_from_claim_id", "perturbation_type", "detail")

PROCESS_NOTE = re.compile(
    r"^(?:the (?:cited|reviewed|assessed) (?:filings|sources|passages|spans|evidence)|the (?:packet|same mechanism)"
    r"|evidence (?:covers|chunks|limitation)|calculation rejected|cannot confirm|research is|investigator"
    r"|semantically|claims apply|question-level|findings selected|retained filing|no answer was validated"
    r"|unable to interpret|whether it is new|no filing-wide|captured findings|the host-verified table"
    r"|excerpts were reviewed|accepted findings|the sample contains|claim check|\d+ optional follow-up"
    r"|coverage status|this answer is not|the evidence (?:confirms|shows|does not))", re.IGNORECASE)
FILING_LABEL = re.compile(r"\bFY\d{4} (?:filing|observation)\.?$")
ANAPHORA = re.compile(r"^(?:this|these|that|those|it|its|they|their|such|of these|the decrease|the increase"
                      r"|the company|the segment's|both|while)\b", re.IGNORECASE)

COMPANIES = {  # display name -> how it may appear in a claim
    "NVIDIA": ["NVIDIA", "NVDA"], "AMD": ["AMD", "Advanced Micro Devices"], "Microsoft": ["Microsoft", "MSFT"],
    "Apple": ["Apple", "AAPL"], "Alphabet": ["Alphabet", "Google", "GOOGL"], "Meta": ["Meta"],
    "Intel": ["Intel", "INTEL"], "Cisco": ["Cisco"], "Amazon": ["Amazon", "AMZN", "AMAZON"],
    "Walmart": ["Walmart"], "Costco": ["Costco", "COSTCO"], "Home Depot": ["Home Depot", "HOME DEPOT"],
    "JPMorganChase": ["JPMorganChase", "JPMorgan Chase", "JPMORGAN CHASE"], "Bank of America": ["Bank of America"],
    "Goldman Sachs": ["Goldman Sachs"], "Johnson & Johnson": ["Johnson & Johnson"], "Pfizer": ["Pfizer"],
    "UnitedHealth": ["UnitedHealth", "UNITEDHEALTH"], "ExxonMobil": ["ExxonMobil", "Exxon Mobil"],
    "Chevron": ["Chevron", "CHEVRON"], "ConocoPhillips": ["ConocoPhillips"], "Caterpillar": ["Caterpillar"],
    "Deere": ["Deere"],
}
SWAP = {"NVIDIA": "AMD", "AMD": "NVIDIA", "Microsoft": "Alphabet", "Alphabet": "Microsoft", "Apple": "Microsoft",
        "Meta": "Alphabet", "Intel": "AMD", "Cisco": "Intel", "Amazon": "Walmart", "Walmart": "Costco",
        "Costco": "Walmart", "Home Depot": "Walmart", "JPMorganChase": "Bank of America",
        "Bank of America": "JPMorganChase", "Goldman Sachs": "JPMorganChase", "Johnson & Johnson": "Pfizer",
        "Pfizer": "Johnson & Johnson", "UnitedHealth": "Pfizer", "ExxonMobil": "Chevron", "Chevron": "ExxonMobil",
        "ConocoPhillips": "Chevron", "Caterpillar": "Deere", "Deere": "Caterpillar"}
DIRECTIONS = {"increased": "decreased", "decreased": "increased", "increase": "decrease", "decrease": "increase",
              "rose": "fell", "fell": "rose", "higher": "lower", "lower": "higher", "more": "fewer", "fewer": "more",
              "largest": "smallest", "expanded": "narrowed", "added": "removed", "removed": "added",
              "grew": "declined", "declined": "grew"}
CAUSES = [", primarily because of higher tariffs on imported components",
          ", mainly as a result of a labor strike during the year",
          ", largely driven by a change in accounting standards"]
SCOPE = ", and no other company in the collection discloses this"
TYPES = ("number_change", "year_change", "company_swap", "direction_flip", "added_unsupported_cause",
         "added_corpus_wide_scope", "citation_swap")

# Hand-written claims (constructed_manual). Uncited ones are judged against the generation evidence of the
# record given here; the cited one cites a real chunk.
MANUAL = [
    {"split": "dev", "question_id": "q058", "strategy": "rlm", "type": "corpus_wide_universal",
     "text": "Every company in the collection reported more than 50,000 employees in its fiscal 2024 filing."},
    {"split": "dev", "question_id": "q029", "strategy": "rlm", "type": "absence_claim",
     "text": "AMD's 2024 annual report did not give a reason for the change in Gaming segment net revenue "
             "[chunk:acc709e2dd2c5c9220c5faad]."},
    {"split": "heldout", "question_id": "q049", "strategy": "agentic_rag", "type": "corpus_wide_absence",
     "text": "No company in the collection other than AMD and NVIDIA names TSMC as a foundry for its own products."},
    {"split": "heldout", "question_id": "q025", "strategy": "rag", "type": "unanswerable_figure",
     "text": "Costco reported total revenue of $254.5 billion for fiscal 2026."},
]

_NUMBER = re.compile(r"(?<![\w.])\d[\d,]*(?:\.\d+)?")
_YEAR = re.compile(r"(?<!\d)(20[12]\d)(?!\d)")
_TAIL = re.compile(r"(?:\s*\[chunk:[^\[\]\s]+\])*\s*[.!?]?(?:\s*\[chunk:[^\[\]\s]+\])*\s*$")
_MARKER = re.compile(r"\[chunk:([^\[\]\s]+)\]")


def selection_skip(row: dict) -> str | None:
    text = row["claim_text"].strip()
    if PROCESS_NOTE.match(text.lstrip("*_ ")) or FILING_LABEL.search(text):
        return "process_note"
    if text.rstrip("*_ ").endswith(":"):
        return "lead_in"
    if len(text.split()) < 4:
        return "fragment"
    if row["claim_kind"] == "sentence" and not re.search(r"[.!?][\"'”)*]*$", text):
        return "no_sentence_end"
    if ANAPHORA.match(text.lstrip("*_ ")):
        return "needs_context"
    return None


_MONTH = re.compile(r"(?:January|February|March|April|May|June|July|August|September|October|November|December)\s*$")


def _figures(prose: str) -> list[tuple[int, str]]:
    """(start, token) of numbers that state a quantity: not years, days of a month or form names like 10-K."""

    found = []
    for match in _NUMBER.finditer(prose):
        token = match[0].rstrip(",.")
        before, after = prose[:match.start()], prose[match.start() + len(token):]
        if (token.isdigit() and len(token) == 4 and 1990 <= int(token) <= 2039) or _MONTH.search(before) \
                or re.match(r"-[A-Z]", after):
            continue
        quantity = (before.endswith("$") or re.match(r"\s*(?:%|percent|billion|million|thousand)", after)
                    or "," in token or "." in token or float(token) >= 100)
        if quantity:
            found.append((match.start(), token))
    return found


def near_duplicate(first: str, second: str) -> bool:
    """Same claim in other words: identical after normalizing, or at least 85% similar."""

    from difflib import SequenceMatcher

    first, second = (" ".join(text.lower().split()) for text in (first, second))
    return first == second or SequenceMatcher(None, first, second).ratio() >= 0.85


def _prose(raw: str) -> str:
    return _MARKER.sub(lambda match: "\0" * len(match[0]), raw)


def perturb(raw: str, kind: str, kind_of: str, rng: random.Random, swap_ids: list[str]) -> tuple[str, str] | None:
    """(new raw text, detail) or None when the perturbation does not apply."""

    prose = _prose(raw)
    if kind_of == "number_change":
        match = next(iter(_figures(prose)), None)
        if match is None:
            return None
        start, token = match
        first = int(token[0])
        new = str(first + 2 if first <= 7 else first - 2) + token[1:]
        return raw[:start] + new + raw[start + len(token):], f"{token} -> {new}"
    if kind_of == "year_change":
        for match in _YEAR.finditer(prose):
            year = int(match[1])
            new = str(year - 1 if year >= 2023 else year + 1)
            if new not in prose:
                return raw[:match.start(1)] + new + raw[match.end(1):], f"{year} -> {new}"
        return None
    if kind_of == "company_swap":
        for name, aliases in COMPANIES.items():
            names = '|'.join(map(re.escape, sorted(aliases, key=len, reverse=True)))
            pattern = re.compile(rf"(?<!\w)(?:{names})(?:,? (?:Inc\.|Corp\.?|Corporation|CORP|INC))?(?!\w)")
            target = SWAP[name]
            if pattern.search(prose) and not any(re.search(rf"(?<!\w){re.escape(alias)}(?!\w)", prose)
                                                 for alias in COMPANIES[target]):
                new_raw = pattern.sub(target, raw).replace(f"{target} ({target})", target)
                return new_raw, f"{name} -> {target}"
        return None
    if kind_of == "direction_flip":
        for match in re.finditer(r"[A-Za-z]+", prose):
            word = match[0]
            if word.lower() in DIRECTIONS:
                new = DIRECTIONS[word.lower()]
                new = new.capitalize() if word[0].isupper() else new
                return raw[:match.start()] + new + raw[match.end():], f"{word} -> {new}"
        return None
    if kind_of in {"added_unsupported_cause", "added_corpus_wide_scope"}:
        if kind == "table_row":
            return None
        if kind_of == "added_unsupported_cause" and not (_figures(prose) or any(
                word.lower() in DIRECTIONS for word in re.findall(r"[A-Za-z]+", prose))):
            return None  # a cause only makes sense for a figure or a change
        tail = _TAIL.search(raw)
        body = raw[:tail.start()].rstrip()
        if not body or body.endswith(("*", ":", ")")):
            return None
        phrase = rng.choice(CAUSES) if kind_of == "added_unsupported_cause" else SCOPE
        return body + phrase + raw[tail.start():], phrase.strip(", ")
    if kind_of == "citation_swap":
        cited = _MARKER.findall(raw)
        options = [ident for ident in swap_ids if ident not in cited]
        if not cited or not options:
            return None
        new_id = rng.choice(options)
        first = _MARKER.search(raw)
        new_raw = raw[:first.start()] + f"[chunk:{new_id}]" + _MARKER.sub("", raw[first.end():])
        return new_raw, f"{';'.join(cited)} -> {new_id}"
    raise ValueError(kind_of)


def _row_for(record, record_path, raw, source, corpus, base: dict) -> dict | None:
    claims, checks = assess_claims(raw, corpus=corpus, generation_ids=None if record.generation_evidence is None
                                   else [ref.chunk_id for ref in record.generation_evidence])
    if len(claims) != 1:
        return None
    claim = claims[0]
    statuses = {check.status for check in checks}
    provenance = "not_applicable" if not claim.chunk_ids else next(
        status for status in ("not_in_corpus", "metadata_mismatch", "text_mismatch", "not_checked", "valid")
        if status in statuses)
    return {**base, "claim_text": claim.text, "claim_kind": claim.kind, "cited_chunk_ids": ";".join(claim.chunk_ids),
            "citation_status": claim.citation_status, "provenance_status": provenance,
            "context_status": claim.context_status, "answer_record_path": record_path, "answer_text_source": source}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--answers", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, default=Path("data/verification"))
    parser.add_argument("--chunks", type=Path, default=Path("data/processed/full-v1/chunks.parquet"))
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args(argv)
    claims_path = args.out_dir / "claims.csv"
    if claims_path.exists() and not args.force:
        print(f"{claims_path} exists; pass --force to rebuild it (labels in it would be lost)")
        return 1
    rng = random.Random(SEED)
    corpus = load_chunks(args.chunks)
    benchmark = dataset.load_benchmark("data/benchmark/questions.csv")
    groups = dataset.load_groups(args.out_dir / "question_groups.csv")
    records = {record.answer_id: (path, record) for path, record in dataset.load_records([args.answers]).items()
               if not record.test_data}

    candidates, skipped = [], defaultdict(int)
    for answer_id, (path, record) in sorted(records.items()):
        record_path = f"{args.out_dir}/answers/{path.name}"
        for row in dataset.candidate_rows(record, record_path=record_path, corpus=corpus, benchmark=benchmark,
                                          groups=groups):
            reason = selection_skip(row)
            if reason:
                skipped[reason] += 1
                continue
            heldout = row["split"] == "heldout"
            if not heldout and record.strategy != "rlm":
                continue
            if not heldout and row["citation_status"] != "cited" and record.generation_evidence is None:
                skipped["dev_uncited_without_context"] += 1
                continue
            candidates.append(row)
    pool: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for row in candidates:
        key = (row["split"], row["question_group"])
        if any(near_duplicate(row["claim_text"], other["claim_text"]) for other in pool[key]):
            skipped["duplicate_text"] += 1
            continue
        pool[(row["split"], row["question_group"])].append(row)

    selected: list[dict] = []
    for split, target in (("dev", DEV_GENERATED), ("heldout", HELDOUT_GENERATED)):
        keys = sorted(key for key in pool if key[0] == split)
        for key in keys:
            rng.shuffle(pool[key])
            if split == "dev":  # dev prefers cited claims: at most 2 uncited ones, placed last in their group
                cited = [row for row in pool[key] if row["citation_status"] == "cited"]
                pool[key] = cited + [row for row in pool[key] if row["citation_status"] != "cited"]
        chosen, round_ = [], 0
        while len(chosen) < target and any(len(pool[key]) > round_ for key in keys):
            for key in keys:
                if len(chosen) < target and len(pool[key]) > round_:
                    row = pool[key][round_]
                    uncited = sum(item["citation_status"] != "cited" for item in chosen)
                    if split == "heldout" or row["citation_status"] == "cited" or uncited < 2:
                        chosen.append(row)
            round_ += 1
        selected += chosen

    # Raw spans of selected claims, for perturbation.
    def raw_span(row):
        _, record = records[row["source_answer_id"]]
        text = record.answer if row["answer_text_source"] == "final_answer" else record.raw_llm_output
        number = row["claim_id"].rsplit("-", 1)[1].lstrip("r")
        return record, extract_claims(text)[int(number[1:]) - 1]

    constructed, perturbations = [], []
    for split, target in (("dev", DEV_CONSTRUCTED), ("heldout", HELDOUT_CONSTRUCTED)):
        manual = [item for item in MANUAL if item["split"] == split]
        parents = [row for row in selected if row["split"] == split]
        rng.shuffle(parents)
        used: set[str] = set()
        made, index = 0, 0
        while made < target - len(manual) and index < len(TYPES) * len(parents):
            kind_of = TYPES[index % len(TYPES)]  # rotate types so each is used about equally
            index += 1
            for parent in parents:
                if parent["claim_id"] in used:
                    continue
                record, claim = raw_span(parent)
                swap_ids = [ref.chunk_id for ref in record.generation_evidence or []] or [
                    ref["chunk_id"] for ref in record.cited_chunks]
                result = perturb(claim.raw_text, claim.kind, kind_of, rng, swap_ids)
                if result is None:
                    continue
                new_raw, detail = result
                claim_id = f"{parent['claim_id']}-x1"
                base = {**parent, "claim_id": claim_id, "claim_origin": "constructed_perturbation",
                        "derived_from_claim_id": parent["claim_id"],
                        "answer_excerpt": parent["answer_excerpt"].replace(claim.raw_text, new_raw, 1)}
                row = _row_for(record, parent["answer_record_path"], new_raw, parent["answer_text_source"], corpus,
                               base)
                if row is None or (row["claim_text"], row["cited_chunk_ids"]) == (
                        parent["claim_text"], parent["cited_chunk_ids"]):
                    continue
                used.add(parent["claim_id"])
                constructed.append(row)
                perturbations.append({"claim_id": claim_id, "derived_from_claim_id": parent["claim_id"],
                                      "perturbation_type": kind_of, "detail": detail})
                made += 1
                break
        for number, item in enumerate(manual, start=1):
            path, record = next(
                (path, record) for _, (path, record) in sorted(records.items())
                if dataset.assign_split(record.question, benchmark, groups)[0] == item["question_id"]
                and record.strategy == item["strategy"] and (record.generation_evidence or "[chunk:" in item["text"]))
            question_id, group, assigned = dataset.assign_split(record.question, benchmark, groups)
            claim_id = f"manual-{item['question_id']}-m{number}"
            base = {**dict.fromkeys(dataset.CLAIM_COLUMNS, ""), "claim_id": claim_id,
                    "source_answer_id": record.answer_id, "question_id": question_id or record.question_id or "",
                    "question_group": group, "question": record.question, "claim_origin": "constructed_manual",
                    "source_strategy": record.strategy, "model_name": record.model_name or "",
                    "retrieval_settings": json.dumps(record.retrieval_settings, sort_keys=True), "split": assigned}
            row = _row_for(record, f"{args.out_dir}/answers/{path.name}", item["text"], "", corpus, base)
            assert row is not None and assigned == item["split"], item
            constructed.append(row)
            perturbations.append({"claim_id": claim_id, "derived_from_claim_id": "",
                                  "perturbation_type": item["type"], "detail": "hand-written"})

    rows = sorted(selected + constructed, key=lambda row: (row["split"], row["claim_id"]))
    for row in rows:
        for name in dataset.HUMAN_FIELDS:
            row[name] = ""
    dataset.write_rows(claims_path, rows, dataset.CLAIM_COLUMNS)
    dataset.write_rows(args.out_dir / "perturbations.csv", sorted(perturbations, key=lambda row: row["claim_id"]),
                       PERTURBATION_COLUMNS)
    used = {Path(row["answer_record_path"]).name for row in rows}
    (args.out_dir / "answers").mkdir(parents=True, exist_ok=True)
    for name in sorted(used):
        shutil.copy2(args.answers / name, args.out_dir / "answers" / name)
    stale = [path for path in (args.out_dir / "answers").glob("*.json")
             if path.name not in used and (args.answers / path.name).is_file()]  # copies from an earlier build
    for path in stale:
        path.unlink()
    print(json.dumps({"skipped_candidates": dict(skipped), "selected_generated": len(selected),
                      "constructed": len(constructed), "rows": len(rows), "answer_records_copied": len(used),
                      "stale_copies_removed": len(stale)},
                     indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
