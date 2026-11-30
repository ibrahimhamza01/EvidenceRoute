"""Synthetic regressions for candidate budgets, windows, periods, grounding, and comparisons.

The entities, amounts, and paraphrases are fixtures. They are not benchmark questions,
companies, or gold chunk ids.
"""

import csv
from dataclasses import replace
from types import SimpleNamespace

import pytest

from evidenceroute.ingestion.processor import chunk_sections, write_parquet
from evidenceroute.research.rlm import CorpusEnvironment
from evidenceroute.research.rlm.comparison import (
    ComparisonDraft, ranked_cross_year_pairs, render_comparisons, resolve_comparison,
)
from evidenceroute.research.rlm.coordination import _generic, _keep_conclusion
from evidenceroute.research.rlm.coverage import SectionTarget
from evidenceroute.research.rlm.discovery import Candidate, DiscoverySpec, discover_research_plan
from evidenceroute.research.rlm.findings import (
    Finding, FindingEvidence, FindingValidationError, RequirementAssessment, SpanFindingDraft, gap_contradicted, present_supported_text,
    retain_supported_sentences, unsupported_assertion,
)
from evidenceroute.research.rlm.obligations import InformationSlot, slot_id, text_has_period
from evidenceroute.research.rlm.planning import (
    CompanyPartition, InformationRequirement, ResearchIntent, ResearchPlan,
)
from evidenceroute.research.rlm.retrieval_runtime import (
    RetrievalConfiguration, bound_section_candidates, bounded_evidence_window, fusion_score, retrieval_queries,
)
from evidenceroute.research.rlm.recursive import RecursiveSession
from evidenceroute.research.rlm.spans import passage_spans
from evidenceroute.research.rlm.synthesis import BoundOperand, Conclusion
from evidenceroute.research.rlm.tools import EvidenceRef
from evidenceroute.retrieval.hybrid import FusedHit
from evidenceroute.schemas import Filing, Section


class _Vectors:
    """Planted vectors. The query and the berth sentence share an axis; the lead sentence does not."""

    def embed_query(self, text):
        return (1.0, 0.0) if "wharf" in text.casefold() else (0.0, 1.0)

    def embed_documents(self, texts):
        return [(1.0, 0.0) if "berth" in text.casefold() else (0.0, 1.0) for text in texts]


def _hit(chunk_id, *, semantic=False, ranks=(), terms=("harbor pilot fees",)):
    return Candidate(chunk_id, () if semantic else terms, ("0:10",), semantic=semantic, ranks=ranks)


def _ref(year, chunk="c1"):
    return EvidenceRef("northwind-doc", "item_7", chunk, "NWRD", year, "https://example.test/northwind")


def _finding(fid, quote, year=2024, claim=None):
    return Finding(
        fid, "Northwind", claim or quote, (FindingEvidence(_ref(year, fid), quote, "0:12"),),
        "analyzed", "partial", None, None,
    )


def _slot(kind, subject, periods=(), related=None):
    return InformationSlot(
        InformationRequirement(kind=kind, subject=subject, related=related, periods=periods),
        (SectionTarget("northwind-doc", "item_7"),),
    )


def test_strong_lexical_match_survives_a_full_semantic_list():
    lexical = [_hit("harbor"), _hit("incidental", terms=("fees",))]
    semantic = [
        _hit("occupancy", semantic=True, ranks=(("dense", 9), ("fused", 4))),
        _hit("berth", semantic=True, ranks=(("dense", 1), ("fused", 1))),
    ]

    def strong(hit):
        return hit.chunk_id == "harbor"

    chosen = bound_section_candidates(lexical, semantic, limit=2, strong=strong)
    assert [hit.chunk_id for hit in chosen] == ["harbor", "berth"]
    assert chosen[0].semantic is False
    assert fusion_score(chosen[1].ranks) > fusion_score(semantic[0].ranks)


def test_duplicate_semantic_row_keeps_the_better_rank_across_queries():
    from evidenceroute.research.rlm.retrieval_runtime import best_ranks

    first = (("dense", 8), ("bm25", 2))
    second = (("dense", 1), ("fused", 3))
    merged = best_ranks(first, second)
    assert dict(merged) == {"bm25": 2, "dense": 1, "fused": 3}


def test_semantic_window_selects_a_non_leading_sentence_and_its_unit():
    text = "Harbor fees were unchanged during the year. Berth charges fell to $4.2. million after the tariff revision."
    spans = passage_spans(text)
    window = bounded_evidence_window(text, query="wharf dues", embedder=_Vectors())
    excerpt = " ".join(text[slice(*spans[span])] for span in window)
    assert "Berth charges fell to $4.2." in excerpt
    assert "million after the tariff revision." in excerpt
    assert "Harbor fees were unchanged" not in excerpt
    assert set(window) <= set(spans)
    fallback = bounded_evidence_window(text, query="wharf dues")
    assert fallback and set(fallback) <= set(spans)


def test_equivalent_reporting_periods_stay_distinct_from_calendar_and_comparative_years():
    fiscal = "During fiscal year 2024, berth revenue was $4.2 million."
    comparative = "Berth revenue was $4.2 million, compared with 2023."
    calendar = "Calendar year 2024 berth revenue was $4.2 million."
    assert text_has_period("FY2024", fiscal)
    assert text_has_period("fiscal year 2024", "Revenue in FY2024 fell.")
    assert not text_has_period("fiscal year 2024", calendar)
    assert not text_has_period("calendar year 2024", fiscal)
    value = _slot("value", "berth revenue", ("FY2024",))
    change = _slot("change", "berth revenue", ("FY2023", "FY2024"))
    filing_year_only = _finding("bare", "Berth revenue was $4.2 million.", 2024)
    comparative_finding = _finding("cmp", comparative, 2024)
    assert value.grounded(filing_year_only)
    assert not _slot("value", "berth revenue", ("calendar year 2024",)).grounded(filing_year_only)
    assert not value.grounded(_finding("base", "Berth revenue was $4.2 million compared with 2024.", 2023))
    assert change.grounded(comparative_finding)


def test_requirement_assessments_bind_paraphrases_but_overlap_is_not_support():
    slot = _slot("value", "berth revenue", ("FY2024",))
    ident = slot_id(slot)
    paraphrase = _finding("match", "Docking charges brought in $4.2 million in fiscal year 2024.")
    unrelated = _finding("other", "Berth revenue was discussed. Fuel expense was $4.2 million in FY2024.")
    assert slot.rank(paraphrase.claim, 2024)[0] == 0
    assert not slot.covered((replace(unrelated, requirement_ids=(ident,)),))
    assert not slot.covered((paraphrase,))
    assert not slot.covered((_finding("words", "Berth revenue was $4.2 million in FY2024."),))

    assessed = RequirementAssessment(requirement_id=ident, entailment="supports",
                                    rationale="Docking charges are the income from berths.")
    draft = SpanFindingDraft(
        claim=paraphrase.claim, analysis_status="analyzed",
        evidence=[{"chunk_id": "c1", "span_id": "0:10"}], requirement_assessments=[assessed],
    )
    session = SimpleNamespace(runner=SimpleNamespace(_ledger=SimpleNamespace(information=(slot,))))
    kept = RecursiveSession._requirement_assessments(session, draft, paraphrase)
    assert slot.covered((replace(paraphrase, requirement_assessments=kept),))
    assert not slot.covered((replace(unrelated, requirement_assessments=(
        assessed.model_copy(update={"entailment": "does_not_support"}),)),))

    answer = "Berth revenue totaled $4.2 million in FY2024."
    refs = {"d1": paraphrase, "d2": unrelated}
    payload = {"statement": answer, "disposition": "answered", "refs": ["d1", "d2"]}
    assessment = {**assessed.model_dump(), "refs": ["d1"]}
    result = _generic({**payload, "requirement_assessments": [assessment]}, refs, (), None, (slot,))
    assert slot.covered(tuple(refs.values()), answer, result.requirement_assessments)
    for rejected in (
        {**assessment, "refs": ["d9"]},
        {**assessment, "refs": ["d2"], "entailment": "does_not_support"},
        {**assessment, "answer": "A different statement."},
    ):
        result = _generic({**payload, "requirement_assessments": [rejected]}, refs, (), None, (slot,))
        assert not slot.covered(tuple(refs.values()), answer, result.requirement_assessments)
    assert not slot.covered((unrelated,), answer)
    assert not slot.grounded_binding((paraphrase,), answer.replace("FY2024", "FY2023"))
    assert not slot.grounded_binding((paraphrase,), answer.replace("$4.2", "$5.2"))


def test_change_can_bind_two_periods_but_cannot_borrow_an_uncited_value():
    slot = _slot("change", "berth revenue", ("FY2023", "FY2024"))
    earlier = _finding("old", "Docking charges brought in $5 million.", 2023)
    later = _finding("new", "Docking charges brought in $4 million.", 2024)
    answer = "Berth revenue went from $5 million in FY2023 to $4 million in FY2024."
    refs = {"d1": earlier, "d2": later}
    assessment = {"requirement_id": slot_id(slot), "entailment": "supports", "refs": ["d1", "d2"],
                  "rationale": "The receipts from docking charges decreased across the two filing periods."}
    payload = {"statement": answer, "disposition": "answered", "refs": ["d1", "d2"],
               "requirement_assessments": [assessment]}
    result = _generic(payload, refs, (), None, (slot,))
    assert slot.covered((earlier, later), answer, result.requirement_assessments)

    wrong_source = replace(earlier, evidence=tuple(
        replace(part, source=replace(part.source, document_id="out-of-scope")) for part in earlier.evidence
    ))
    assert not slot.covered((wrong_source, later), answer, result.requirement_assessments)
    result = _generic({**payload, "requirement_assessments": [{**assessment, "refs": ["d2"]}]},
                      refs, (), None, (slot,))
    assert not slot.covered((earlier, later), answer, result.requirement_assessments)


def test_mixed_conclusion_keeps_the_supported_sentence():
    quote = "Berth revenue was $4.2 million in fiscal year 2024."
    mixed = f"{quote} The company reported $9.9 billion of unrelated cargo."
    kept = retain_supported_sentences(mixed, (quote,), (2024,))
    assert kept == quote
    assert unsupported_assertion("The company does not disclose this metric in its filing.", (quote,))
    stated = "The company does not provide unit volumes."
    assert retain_supported_sentences(stated, (stated,), (2024,)) == stated
    finding = _finding("f1", quote)
    with pytest.raises(FindingValidationError) as rejected:
        _generic(
            {"statement": "Berth revenue was $9.9 billion.", "disposition": "answered", "refs": ["s1"]},
            {"s1": finding}, (), None,
        )
    assert rejected.value.issue.code == "unsupported_amount"
    salvaged = _generic(
        {"statement": mixed, "disposition": "answered", "refs": ["s1"]},
        {"s1": finding}, (), None,
    )
    assert salvaged.statement == quote
    assert salvaged.disposition == "partial"


def test_correction_keeps_an_independently_supported_cause():
    quote = "Berth revenue was $4.2 million. The decrease was due to lower pilot fees."
    finding = _finding("f1", quote)
    binding = BoundOperand(ticker="NWRD", filing_year=2024, section_id="item_7", finding_id="f1")
    full = Conclusion(
        statement=quote, disposition="partial", bindings=(binding,),
    )
    shortened = full.model_copy(update={"statement": "Berth revenue was $4.2 million."})
    kept = [full]
    _keep_conclusion(kept, shortened)
    assert kept == [full]
    reworded = full.model_copy(update={"statement": "Berth revenue was $4.2 million. The decrease was due to lower pilot fees."})
    _keep_conclusion(kept, reworded)
    assert kept == [reworded]


def test_repeated_and_contradicted_gap_statements_collapse():
    quote = "Berth revenue was $4.2 million in 2024. The decrease was due to lower pilot fees."
    gap = "The 2024 reason is not in the reviewed passages."
    statement = f"Berth revenue was $4.2 million. {gap} {gap}"
    text, notes = present_supported_text(statement, (gap, "The estimates use different units."), (quote,))
    assert gap not in text
    assert text.count("Berth revenue") == 1
    assert notes == ("The estimates use different units.",)
    assert gap_contradicted(gap, (quote,))


def test_different_topics_and_silence_are_not_novelty():
    earlier = _finding(
        "1", "Warehouse leases constrain pallet storage at the coastal terminal.", 2023,
    )
    later = _finding(
        "2", "Pilot shortages constrain vessel calls at the coastal terminal.", 2024,
    )
    draft = ComparisonDraft.model_validate({
        "risk": "Terminal constraint", "same_risk": "no",
        "assessments": [
            {"finding_index": 1, "relevance": "infrastructure", "entailment": "supports",
             "rationale": "Scoped judgment.", "infrastructure_connection": "Storage constraint."},
            {"finding_index": 2, "relevance": "infrastructure", "entailment": "supports",
             "rationale": "Scoped judgment.", "infrastructure_connection": "Vessel constraint."},
        ],
    })
    comparison = resolve_comparison(draft, [earlier, later], (2023, 2024))
    assert comparison.outcome == "possible_new_needs_review"
    assert comparison.same_risk == "no"
    assert comparison.finding_ids == ("1", "2")
    silent = ComparisonDraft.model_validate({
        "risk": "Terminal constraint", "same_risk": "uncertain",
        "assessments": [
            {"finding_index": 1, "relevance": "other", "entailment": "uncertain",
             "rationale": "Different topic.", "infrastructure_connection": "Not this mechanism."},
            {"finding_index": 2, "relevance": "infrastructure", "entailment": "supports",
             "rationale": "Scoped judgment.", "infrastructure_connection": "Vessel constraint."},
        ],
    })
    missed = resolve_comparison(silent, [earlier, later], (2023, 2024))
    assert missed.outcome == "possible_new_needs_review"
    rendered = render_comparisons((missed,))
    assert "Whether it is new remains unresolved" in rendered
    assert "1" in missed.finding_ids and "2" in missed.finding_ids
    same = _finding("3", "Too few harbor navigators limit ship arrivals.", 2023)
    prior_match = draft.assessments[0].model_copy(update={
        "rationale": "Harbor navigators are the pilots who guide vessels into port.",
        "infrastructure_connection": "Too few pilots limit arrivals.",
    })
    matched = resolve_comparison(draft.model_copy(update={
        "same_risk": "yes", "assessments": [prior_match, draft.assessments[1]],
    }), [same, later], (2023, 2024))
    assert matched.outcome == "comparable_both_years"

    class MechanismVectors:
        def embed_documents(self, texts):
            return [(0.0, 1.0) if "Warehouse" in text else (1.0, 0.0) for text in texts]

    candidates = (same, earlier, later)
    assert ranked_cross_year_pairs(candidates, (2023, 2024)) == [(earlier, later), (same, later)]
    assert ranked_cross_year_pairs(candidates, (2023, 2024), embedder=MechanismVectors()) == [
        (same, later), (earlier, later),
    ]


def test_retrieval_queries_drop_a_query_already_contained_in_another():
    plan = SimpleNamespace(intent=SimpleNamespace(
        question="What berth fees did Northwind report for fiscal year 2024?",
        information_requirements=(
            InformationRequirement(kind="value", subject="berth fees", periods=("FY2024",)),
            InformationRequirement(kind="description", subject="pilot shortage"),
        ),
    ))
    spec = DiscoverySpec(topic="Berth fees", phrases=("berth fees",))
    queries = retrieval_queries(plan, spec)
    assert queries[0].startswith("What berth fees")
    assert len(queries) == len(set(queries))
    assert any("pilot shortage" in query.casefold() for query in queries)
    assert sum(query.casefold().count("berth fees") for query in queries) >= 1


class _ScriptedHybrid:
    def __init__(self, hits):
        self.hits = hits
        self.filters = []

    def search_with_details(self, query, top_k=10, filters=None):
        self.filters.append((query, filters))
        matched = [hit for hit in self.hits if filters is None or filters.matches(hit.chunk)]
        return matched[:top_k]


def _ledger(tmp_path):
    manifest = tmp_path / "filings_manifest.csv"
    cik, year = "0000000099", 2024
    accession = "0000000099-24-000001"
    document_id = f"{cik}_{accession}"
    url = "https://www.sec.gov/Archives/edgar/data/99/000000009924000001/report.htm"
    filing = Filing(
        document_id=document_id, company_name="Northwind Logistics", ticker="NWRD", cik=cik,
        accession_number=accession, form_type="10-K", fiscal_year=year, report_period_end=f"{year}-12-31",
        filing_date=f"{year}-02-01", primary_document="report.htm", source_url=url,
    )
    text = (
        "Harbor pilot fees rose after the tariff.\n"
        "Wharf occupancy stayed flat through the season.\n"
        "Berth charges are a separate schedule.\n"
    )
    section = Section(document_id=document_id, section_id="item_7", section_name="Management", text=text, source_url=url)
    rows = [filing.model_dump(mode="json", exclude_none=True)]
    with manifest.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    chunks = chunk_sections([section], filing, max_chars=48, overlap_chars=0)
    write_parquet([section], chunks, tmp_path)
    return manifest, tmp_path, filing, chunks


def test_discovery_reserves_a_lexical_match_and_skips_a_covered_follow_up_query(tmp_path):
    manifest, directory, filing, chunks = _ledger(tmp_path)
    by_text = {chunk.text.strip(): chunk for chunk in chunks}
    harbor = next(chunk for text, chunk in by_text.items() if text.startswith("Harbor pilot"))
    occupancy = next(chunk for text, chunk in by_text.items() if text.startswith("Wharf occupancy"))
    berth = next(chunk for text, chunk in by_text.items() if text.startswith("Berth charges"))
    retriever = _ScriptedHybrid([
        FusedHit(occupancy, 0.2, ranks={"dense": 9, "fused": 4}),
        FusedHit(berth, 0.9, ranks={"dense": 1, "fused": 1}),
        FusedHit(harbor, 0.1, ranks={"dense": 6, "bm25": 1}),
    ])
    environment = CorpusEnvironment(
        manifest_path=manifest, processed_dir=directory,
        retrieval=RetrievalConfiguration(mode="hybrid"), retriever=retriever,
    )
    question = "What harbor pilot fees does the filing disclose?"
    intent = ResearchIntent(
        company_selection="explicit", companies=("NWRD",), fiscal_years=(2024,), section_ids=("item_7",),
        objective="review", topic="Harbor pilot fees", comprehensive=False, inferred_fields=(), question=question,
        information_requirements=(InformationRequirement(kind="description", subject="pilot shortage"),),
    )
    pair = SectionTarget(filing.document_id, "item_7")
    plan = ResearchPlan(intent, ("NWRD",), (CompanyPartition("NWRD", question, (pair,)),), ())
    spec = DiscoverySpec(topic="Harbor pilot fees", phrases=("harbor pilot fees",), max_candidates_per_section=2)
    scan = discover_research_plan(environment, plan, spec, max_chunks=20, max_pages=8)
    chosen = scan.sections[0].candidates
    assert [hit.chunk_id for hit in chosen] == [harbor.chunk_id, berth.chunk_id]
    assert chosen[0].semantic is False and chosen[1].semantic is True
    assert occupancy.chunk_id not in {hit.chunk_id for hit in chosen}
    assert len(retriever.filters) == 2
    assert all(call[1] is not None and call[1].document_ids == (filing.document_id,) for call in retriever.filters)


def test_packet_assessment_is_reused_only_with_the_unchanged_claim_and_reference():
    slot = _slot("description", "harbor access policy")
    finding = _finding("f1", "The harbor now admits overnight operators.")
    assessed = RequirementAssessment(requirement_id=slot_id(slot), entailment="supports",
                                    rationale="The cited sentence describes the new access policy.")
    finding = replace(finding, requirement_assessments=(assessed,))
    refs = {"d1": finding}
    kwargs = {"aliases": {"r1": slot}}
    draft = {"statement": finding.claim, "disposition": "partial", "refs": ["d1"]}
    unchanged = _generic(draft, refs, (), None, **kwargs)
    assert slot.covered((finding,), unchanged.statement, unchanged.requirement_assessments)
    assert unchanged.semantic_status == "unverified"

    changed = _generic({**draft, "statement": "The harbor now admits overnight visitors."}, refs, (), None, **kwargs)
    assert not changed.requirement_assessments

    for metadata in (
        [{"requirement_id": "r1", "entailment": "supports", "rationale": "Matched.", "refs": []}],
        [{"requirement_id": "r1", "entailment": "supports", "rationale": "Matched.", "refs": ["d99"]}],
    ):
        kept = _generic({**draft, "requirement_assessments": metadata}, refs, (), None, **kwargs)
        assert kept.statement == finding.claim
        assert kept.bindings == unchanged.bindings
        assert not kept.requirement_assessments
    with pytest.raises(FindingValidationError, match="Select only aliases"):
        _generic({**draft, "refs": ["d99"]}, refs, (), None, **kwargs)


def test_numeric_difference_is_calculated_from_literal_compatible_source_values():
    from evidenceroute.research.rlm.obligations import ObligationLedger
    from evidenceroute.research.rlm.synthesis import validate_conclusion

    earlier = _finding("first", "The harbor reported approximately 46,500 employees at December 31, 2023.", 2023)
    later = _finding("second", "The harbor reported 47,700 employees at December 31, 2024.", 2024)
    slot = _slot("difference", "number of employees")
    refs = {"d1": earlier, "d2": later}
    args = {
        "statement": earlier.claim + " " + later.claim, "disposition": "partial", "refs": list(refs),
        "requirement_assessments": [{"requirement_id": "r1", "entailment": "supports",
                                     "rationale": "Both source values measure headcount.", "refs": list(refs)}],
    }
    difference = {"left": {"ref": "d1", "value": "46,500 employees"},
                  "right": {"ref": "d2", "value": "47,700 employees"}}
    known = {finding.finding_id: finding for finding in refs.values()}
    ledger = ObligationLedger((), findings=known, information=(slot,))

    result = _generic({**args, "difference": difference}, refs, (), None, aliases={"r1": slot})
    assert "FY2024) was about 1,200 employees higher" in result.statement
    assert ledger.information_progress((result,))[0].gap is None
    with pytest.raises(ValueError, match="invalid_difference"):
        validate_conclusion(result.model_copy(update={"statement": result.statement.replace("1,200", "1,299")}),
                            known, (), None)

    for replacement in ({"ref": "d9", "value": "47,700 employees"},
                        {"ref": "d2", "value": "47,700"},
                        {"ref": "d2", "value": "47,799 employees"}):
        kept = _generic({**args, "difference": {**difference, "right": replacement}},
                        refs, (), None, aliases={"r1": slot})
        assert kept.statement == args["statement"] and kept.difference is None
        assert ledger.information_progress((kept,))[0].gap is not None


def test_adjacent_exact_spans_supply_units_and_a_causal_continuation():
    from evidenceroute.research.rlm.findings import evidence_passages

    source = _ref(2024)
    start = "Berth revenue was $4.2"
    end = "million in FY2024. The decrease was due to lower pilot fees."
    parts = (FindingEvidence(source, start, f"0:{len(start)}"),
             FindingEvidence(source, end, f"{len(start)+1}:{len(start)+1+len(end)}"))
    finding = replace(_finding("split", start), evidence=parts)
    statement = "Berth revenue was $4.2 million in FY2024 due to lower pilot fees."
    assert retain_supported_sentences(statement, (start, end), (2024,)) is None
    assert retain_supported_sentences(statement, evidence_passages(parts), (2024,)) == statement
    assert not unsupported_assertion("Berth revenue was lower compared with FY2023.",
                                     ("Berth revenue was $4.2 million in FY2024.",
                                      "Berth revenue was $5 million in FY2023."), (2023, 2024))
    assert unsupported_assertion("The company stopped disclosing berth revenue in FY2024.",
                                 evidence_passages(finding.evidence), (2024,))


def test_information_compilation_distinguishes_structure_from_requested_amounts():
    from evidenceroute.research.rlm.obligations import Obligation, compile_information
    from evidenceroute.research.rlm.synthesis import SourceOperand

    pair = SectionTarget("northwind-doc", "item_7")
    obligation = Obligation(SourceOperand(ticker="NWRD", filing_year=2024, section_id="item_7"), (pair,))
    intent = ResearchIntent(
        company_selection="explicit", companies=("NWRD",), fiscal_years=(2024,), section_ids=("item_7",),
        objective="review", topic="Port operations", comprehensive=False, inferred_fields=(),
        question="How did Northwind's operating structure change after the harbor transfer?",
        information_requirements=(
            InformationRequirement(kind="description", subject="operating structure after harbor transfer"),
            InformationRequirement(kind="description", subject="harbor transfer transaction"),
            InformationRequirement(kind="change", subject="operating structure", related="harbor transfer"),
        ),
    )
    plan = ResearchPlan(intent, ("NWRD",), (CompanyPartition("NWRD", intent.question, (pair,)),), ())
    slot, = compile_information(plan, (obligation,))
    assert slot.requirement.kind == "description"
    assert slot.grounded(_finding("f1", "The harbor offices now report to operations."))

    intent = intent.model_copy(update={
        "question": "How did berth revenue change from 2023 to 2024, and what reason did Northwind give?",
        "information_requirements": (
            InformationRequirement(kind="value", subject="berth revenue", per_source=True),
            InformationRequirement(kind="change", subject="berth revenue"),
            InformationRequirement(kind="explanation", subject="berth revenue change"),
        ),
    })
    slots = compile_information(replace(plan, intent=intent), (obligation,))
    assert [slot.requirement.kind for slot in slots] == ["change", "explanation"]
    assert slots[0].requirement.periods == ("2023", "2024")
