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
    first = Conclusion(statement="Berth revenue was $6.2 million in 2023 and $2.6 million in 2024, a decrease of 58%.",
                       disposition="partial", bindings=(binding,))
    paraphrase = first.model_copy(update={"statement": "Berth revenue was $6.2 million in 2023 and $2.6 million in 2024, representing a decrease of 58%."})
    kept = [first]
    _keep_conclusion(kept, paraphrase)
    assert kept == [first]
    reason = Conclusion(statement="The annual report stated that the decrease was due to lower pilot fees.",
                        disposition="partial", bindings=(binding,))
    restated = reason.model_copy(update={"statement": "The decrease was due to lower pilot fees."})
    kept = [reason]
    _keep_conclusion(kept, restated)
    assert len(kept) == 1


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


def test_retrieval_queries_preserve_distinct_information_needs_with_shared_tokens():
    plan = SimpleNamespace(intent=SimpleNamespace(
        question="What berth fees did Northwind report for fiscal year 2024?",
        information_requirements=(
            InformationRequirement(kind="value", subject="berth fees", periods=("FY2024",)),
            InformationRequirement(kind="description", subject="pilot shortage"),
        ),
    ))
    spec = DiscoverySpec(topic="Berth fees", phrases=("berth fees",))
    queries = retrieval_queries(plan, spec)
    assert queries[0] == "What amount was reported for berth fees during FY2024"
    assert plan.intent.question in queries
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


def test_discovery_preserves_lexical_and_semantic_requirement_candidates(tmp_path):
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
    assert {hit.chunk_id for hit in chosen} == {harbor.chunk_id, berth.chunk_id}
    assert {hit.semantic for hit in chosen} == {False, True}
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
    assert [slot.requirement.kind for slot in slots if not slot.dependency_of] == ["change", "explanation"]
    assert slots[0].requirement.periods == ("2023", "2024")


def test_two_period_criterion_compiles_local_dependencies_and_a_company_relationship():
    from evidenceroute.research.rlm.obligations import Obligation, compile_information
    from evidenceroute.research.rlm.synthesis import SourceOperand

    old, new = SectionTarget("older", "policies"), SectionTarget("newer", "policies")
    requirement = InformationRequirement(kind="change", subject="admission prices", periods=("2023", "2024"),
                                         per_source=True)
    intent = ResearchIntent(
        company_selection="explicit", companies=("NWRD",), fiscal_years=(2023, 2024), section_ids=("policies",),
        objective="year_over_year", topic="Admission prices", comprehensive=True, inferred_fields=(),
        question="How did admission prices change from 2023 to 2024?", information_requirements=(requirement,),
    )
    plan = ResearchPlan(intent, ("NWRD",), (CompanyPartition("NWRD", intent.question, (old, new)),), ())
    obligations = tuple(Obligation(SourceOperand(ticker="NWRD", filing_year=year, section_id="policies"), (pair,))
                        for year, pair in zip(intent.fiscal_years, (old, new)))
    parent, earlier, later = compile_information(plan, obligations)
    assert parent.company == "NWRD" and parent.source is None
    assert parent.dependencies == (slot_id(earlier), slot_id(later))
    assert earlier.requirement.periods == ("2023",) and later.requirement.periods == ("2024",)
    finding = _finding("one", "Admission prices were $30 in 2023.", 2023)
    finding = replace(finding, evidence=(replace(finding.evidence[0], source=replace(
        finding.evidence[0].source, document_id="older", section_id="policies",
    )),), requirement_assessments=(RequirementAssessment(
        requirement_id=slot_id(earlier), entailment="supports", rationale="The 2023 admission price is stated.",
    ),))
    assert earlier.support(finding)
    assert not parent.support(finding)
    assert not later.support(finding)


def test_derived_amount_uses_typed_period_operands_and_exact_citations():
    from evidenceroute.research.rlm.synthesis import BoundDifference, DifferenceValue, difference_statement

    earlier = _finding("a", "In the first quarter admissions totaled 12 visitors.")
    later = _finding("b", "In the second quarter admissions totaled 30 visitors.")
    typed = BoundDifference(left=DifferenceValue(finding_id="a", value="12 visitors", period="first quarter"),
                            right=DifferenceValue(finding_id="b", value="30 visitors", period="second quarter"))
    assert difference_statement(typed, {"a": earlier, "b": later}) == (
        "The reported value for NWRD (second quarter) was 18 visitors higher than for NWRD (first quarter)."
    )
    mismatched = typed.model_copy(update={"left": typed.left.model_copy(update={"period": "third quarter"})})
    with pytest.raises(ValueError, match="invalid_difference"):
        difference_statement(mismatched, {"a": earlier, "b": later})


def test_comprehensive_scan_continues_from_cursor_and_charges_semantic_queries_separately(tmp_path):
    manifest, directory, filing, chunks = _ledger(tmp_path)
    hybrid = _ScriptedHybrid([FusedHit(chunk, 0.02, {"dense": i}) for i, chunk in enumerate(chunks, 1)])
    corpus = CorpusEnvironment(manifest_path=manifest, processed_dir=directory,
                               retrieval=RetrievalConfiguration(mode="hybrid"), retriever=hybrid)
    requirement = InformationRequirement(kind="description", subject="pilot fees", scope="source_local")
    intent = ResearchIntent(
        company_selection="explicit", companies=("NWRD",), fiscal_years=(2024,), section_ids=("item_7",),
        objective="review", topic="Harbor pilot fees", comprehensive=True, inferred_fields=(),
        question="Describe harbor pilot fees.", information_requirements=(requirement,),
    )
    from evidenceroute.research.rlm.planning import resolve_research_plan

    plan = resolve_research_plan(intent, corpus)
    spec = DiscoverySpec.from_intent(intent)
    first = discover_research_plan(corpus, plan, spec, max_chunks=1, max_pages=1, max_semantic_queries=1)
    assert first.pages_read == first.semantic_queries == 1
    assert first.sections[0].scan_status == "partially_scanned"
    assert first.sections[0].next_offset == 1
    assert not first.canonical_complete
    continuation = discover_research_plan(corpus, plan, spec, max_chunks=len(chunks), max_pages=1,
                                          max_semantic_queries=1, previous=first)
    assert continuation.canonical_complete
    assert continuation.new_chunks_scanned == len(chunks) - 1
    assert continuation.pages_read == continuation.semantic_queries == 1
    assert len(continuation.sections[0].searched_queries) > len(first.sections[0].searched_queries)
    assert any(match.requirement_index == 1 for hit in continuation.sections[0].candidates for match in hit.queries)


@pytest.mark.parametrize("with_context", [False, True])
def test_empty_capture_preserves_gaps_and_can_recover_productively(tmp_path, with_context):
    from evidenceroute.research.rlm.budget import SharedLimits
    from evidenceroute.research.rlm.controller import RootLimits
    from evidenceroute.research.rlm.corpus_research import CorpusLimits, execute_corpus_research
    from evidenceroute.research.rlm.planning import resolve_research_plan
    from evidenceroute.research.rlm.recursive import RecursiveResearch
    import json

    manifest, directory, _, chunks = _ledger(tmp_path)
    corpus = CorpusEnvironment(manifest_path=manifest, processed_dir=directory)
    first, _, last = chunks
    intent = ResearchIntent(
        company_selection="explicit", companies=("NWRD",), fiscal_years=(2024,), section_ids=("item_7",),
        objective="review", topic="Berth charge schedule", comprehensive=False, inferred_fields=(),
        question="Where are berth charges published?",
        information_requirements=(InformationRequirement(kind="description", subject="berth charge schedule",
                                                         scope="source_local"),),
    )
    plan = resolve_research_plan(intent, corpus)

    class Model:
        def __init__(self, invocation):
            self.child = invocation.depth
            self.calls = 0

        def bind_execution_budget(self, budget):
            self.budget = budget

        def set_host_observation(self, packet):
            self.packet = json.loads(packet)

        def next_action(self, question, tools, obs, *, remaining_seconds):
            self.budget.start_provider_attempt()
            self.calls += 1
            if not self.child:
                return {"type": "tool", "name": "synthesize_research", "arguments": {"conclusions": [{
                    "statement": last.text.strip(), "disposition": "answered", "refs": ["d1"],
                    "requirement_assessments": [{"requirement_id": "r1", "refs": ["d1"], "entailment": "supports",
                                                 "rationale": "The passage names the separate schedule."}],
                }]}}
            if self.calls == 1:
                # The host already delivered the ranked passage. Related fees do not answer the schedule question.
                assert [tool["name"] for tool in tools] == ["submit_findings"]
                assert any(window["chunk_id"] == first.chunk_id for window in self.packet["evidence_windows"])
                return {"type": "tool", "name": "submit_findings", "arguments": {
                    "findings": [], "sufficiency": "needs_evidence" if with_context else "sufficient",
                    "empty_reason": "nonresponsive",
                }}
            windows = [window for window in self.packet.get("evidence_windows", ()) if window["chunk_id"] == last.chunk_id]
            assert windows, self.packet
            return {"type": "tool", "name": "submit_findings", "arguments": {
                "findings": [{"claim": last.text.strip(), "analysis_status": "analyzed",
                              "evidence": [{"chunk_id": last.chunk_id, "span_id": windows[0]["span_ids"][0]}],
                              "requirement_assessments": [{"requirement_id": "r1", "entailment": "supports",
                                                           "rationale": "The separate schedule is stated."}]}],
                "sufficiency": "sufficient",
            }}

    spec = DiscoverySpec.from_intent(intent, ("harbor pilot fees",))
    runner = RecursiveResearch(corpus, Model, shared_limits=SharedLimits(max_depth=1, max_delegations=1),
                               local_limits=RootLimits(max_iterations=3, max_tool_calls=5))
    result = execute_corpus_research(
        plan, runner, discovery=spec, detailed_trace=True,
        limits=CorpusLimits(max_batches=1, max_provider_attempts=8, max_reported_tokens=25_000,
                            max_corpus_attempts=6 if with_context else 3, max_delegations=1,
                            max_partitions=1, deadline_seconds=30.0),
    )
    child = result.diagnostics[1]
    assert child["metrics"]["empty_captures"] == 1, child
    assert result.usage.rejected_submission_records == 0
    assert any(op.get("empty_reason") == "nonresponsive" for step in child["decisions"] for op in step["operations"])
    assert result.answer_disposition == ("answered" if with_context else "insufficient_evidence")
    assert {cite.chunk_id for cite in result.answer_citations} == ({last.chunk_id} if with_context else set())


def test_synthesis_accounts_for_twelve_companies_and_keeps_eleven_supported_findings():
    import json
    from time import monotonic

    from evidenceroute.research.rlm.budget import SharedBudget, SharedLimits
    from evidenceroute.research.rlm.controller import RootLimits
    from evidenceroute.research.rlm.coordination import synthesize
    from evidenceroute.research.rlm.obligations import Obligation, ObligationLedger, compile_information, required_for_answer
    from evidenceroute.research.rlm.publication import publish_coordinated
    from evidenceroute.research.rlm.synthesis import SourceOperand

    companies = tuple(f"ORG{index:02d}" for index in range(12))
    question = "Describe each organization's admission schedule."
    criteria = (InformationRequirement(kind="description", subject="admission schedule", scope="source_local"),)
    intent = ResearchIntent(
        company_selection="all", fiscal_years=(2024,), section_ids=("policies",), objective="review",
        topic="Admission schedule", comprehensive=True, inferred_fields=(), question=question,
        information_requirements=criteria,
    )
    groups = tuple(CompanyPartition(ticker, question, (SectionTarget(f"document-{ticker}", "policies"),))
                   for ticker in companies)
    plan = ResearchPlan(intent, companies, groups, ())
    obligations = tuple(Obligation(SourceOperand(ticker=group.ticker, filing_year=2024, section_id="policies"),
                                   group.targets) for group in groups)
    ledger = ObligationLedger(obligations, information=compile_information(plan, obligations))
    for index, group in enumerate(groups[:-1], 1):
        finding = _finding(f"f{index}", f"{group.ticker} opens to visitors on Tuesdays.")
        source = replace(finding.evidence[0].source, ticker=group.ticker, section_id="policies",
                         document_id=group.targets[0].document_id)
        finding = replace(finding, evidence=(replace(finding.evidence[0], source=source),))
        ledger.retain((finding,))

    class PublishModel:
        def bind_execution_budget(self, budget):
            self.budget = budget

        def set_host_observation(self, packet):
            self.evidence = json.loads(packet)["evidence"]

        def next_action(self, question, tools, observation, *, remaining_seconds):
            self.budget.start_provider_attempt()
            finding, = self.evidence
            return {"type": "tool", "name": "synthesize_research", "arguments": {"conclusions": [{
                "refs": [finding["ref"]], "statement": finding["claim"], "disposition": "partial",
                "requirement_assessments": [{"requirement_id": "r1", "refs": [finding["ref"]], "entailment": "supports",
                                             "rationale": "The opening schedule is reported for this organization."}],
            }]}}

    runner = SimpleNamespace(local_limits=RootLimits(max_iterations=9), clock=monotonic,
                             discovery_scan=None, comparison_scan=None, model_factory=lambda invocation: PublishModel())
    budget = SharedBudget(SharedLimits(max_provider_attempts=12), synthesis=True)
    record, usage, _ = synthesize(runner, plan, "synthetic", ledger, budget, comparative=False,
                                  guidance=None, companies=companies)
    assert usage.provider_attempts == 11
    assert len(record.packets) == 12 and record.packets[-1].companies == ("ORG11",)
    assert not record.packets[-1].acknowledged and not record.packets[-1].finding_ids
    assert set(record.selected) == set(ledger.findings)
    publication = publish_coordinated(record, tuple(ledger.findings.values()), plan,
                                     required=required_for_answer(plan, obligations))
    assert publication.answer_disposition == "partial"
    assert len(publication.answer_citations) == 11
    assert "ORG11" in publication.answer


def test_novelty_needs_direct_history_or_complete_earlier_review():
    from evidenceroute.research.rlm.comparison import CompanyRelationship, ReviewedSpan, validate_company_relationship

    early = SectionTarget("early", "policies")
    late = SectionTarget("late", "policies")
    requirement = InformationRequirement(kind="relationship", subject="public access", scope="cross_source",
                                         relation="novelty")
    slot = InformationSlot(requirement, (early, late), company="NWRD")
    prior = SimpleNamespace(chunk_id="early-chunk", text="Office hours were listed.")
    later = _finding("later", "The site first opened to the public in 2024. In 2023 it served staff only.")
    later = replace(later, evidence=(replace(later.evidence[0], source=replace(
        later.evidence[0].source, document_id="late", section_id="policies",
    )),))
    before = _finding("before", "The site served staff only.", 2023)
    before = replace(before, evidence=(replace(before.evidence[0], source=replace(
        before.evidence[0].source, document_id="early", section_id="policies",
    )),))
    corpus = SimpleNamespace(
        get_filing=lambda doc: SimpleNamespace(fiscal_year=2023 if doc == "early" else 2024),
        read_chunks=lambda *args, **kwargs: SimpleNamespace(items=(prior,), next_offset=None),
    )
    result = CompanyRelationship("NWRD", slot_id(slot), "possible_change", "The site opened to the public.",
                                 "The later statement supports public access.", ("later",))
    findings = {"later": later, "before": before}
    validate_company_relationship(result, slot, findings, corpus)
    novel = replace(result, status="confirmed_novelty")
    with pytest.raises(ValueError, match="incomplete_earlier_semantic_review"):
        validate_company_relationship(novel, slot, findings, corpus)
    direct = replace(novel, direct_history_finding_id="later")
    validate_company_relationship(direct, slot, findings, corpus)
    reviewed = replace(novel, reviewed=tuple(ReviewedSpan(prior.chunk_id, span) for span in passage_spans(prior.text)))
    validate_company_relationship(reviewed, slot, findings, corpus)
    with pytest.raises(ValueError, match="novelty_requires_separate_assessment"):
        validate_company_relationship(replace(result, status="supported_change"), slot, findings, corpus)
    with pytest.raises(ValueError, match="missing_relationship_period"):
        validate_company_relationship(replace(result, status="existing_or_unchanged"), slot, findings, corpus)


def test_checkpoint_carries_an_incomplete_scan_into_continuation(tmp_path):
    from evidenceroute.research.rlm.budget import SharedLimits
    from evidenceroute.research.rlm.checkpoint import continue_research, create_checkpoint, load_checkpoint, save_checkpoint
    from evidenceroute.research.rlm.controller import RootLimits, ScriptedModelClient
    from evidenceroute.research.rlm.corpus_research import CorpusLimits, execute_corpus_research
    from evidenceroute.research.rlm.planning import resolve_research_plan
    from evidenceroute.research.rlm.recursive import RecursiveResearch

    manifest, directory, filing, chunks = _ledger(tmp_path)
    corpus = CorpusEnvironment(manifest_path=manifest, processed_dir=directory)
    intent = ResearchIntent(
        company_selection="explicit", companies=(filing.ticker,), fiscal_years=(2024,), section_ids=("item_7",),
        objective="review", topic="Harbor pilot fees", comprehensive=True, inferred_fields=(),
        question="Describe harbor pilot fees.",
    )
    plan = resolve_research_plan(intent, corpus)
    runner = RecursiveResearch(
        corpus, lambda inv: ScriptedModelClient([
            {"type": "tool", "name": "submit_findings",
             "arguments": {"findings": [], "sufficiency": "needs_evidence", "empty_reason": "nonresponsive"}}
            if inv.depth else {"type": "tool", "name": "synthesize_research", "arguments": {"conclusions": []}},
        ]),
        shared_limits=SharedLimits(max_depth=1, max_delegations=1),
        local_limits=RootLimits(max_iterations=1, max_tool_calls=2),
    )
    limits = CorpusLimits(max_batches=1, max_provider_attempts=4, max_reported_tokens=20_000,
                          max_corpus_attempts=2, max_delegations=1, max_partitions=1, deadline_seconds=30.0,
                          max_scan_chunks=1, max_scan_pages=1)
    result = execute_corpus_research(plan, runner, limits=limits, discovery=DiscoverySpec.from_intent(intent))
    checkpoint = create_checkpoint(corpus, result)
    path = tmp_path / "checkpoint.json"
    save_checkpoint(path, checkpoint)
    restored = load_checkpoint(path, corpus)
    assert restored.version == 8 and restored.discovery_cache.sections[0].next_offset == 1
    assert restored.publication.answer_disposition == "insufficient_evidence"
    resumed = continue_research(restored, runner, limits=limits.model_copy(update={"max_scan_chunks": len(chunks)}))
    assert len(resumed.runs) == 2 and resumed.discovery_cache.canonical_complete
    assert resumed.current_usage.lexical_chunks_scanned == len(chunks) - 1
    assert resumed.research_status == "incomplete"


def test_derived_segment_measurement_rejects_company_totals_and_wrong_period_values():
    from evidenceroute.research.rlm.synthesis import BoundDifference, DifferenceValue, difference_statement

    quotes = {
        "early": (2023, "Harbor segment revenue was $40 million in 2023."),
        "late": (2024, "Harbor segment revenue was $31 million in 2024, compared with $40 million in 2023."),
        "total": (2023, "Consolidated revenue was $75 million in 2023. Harbor segment results may vary."),
    }
    findings = {key: _finding(key, quote, year) for key, (year, quote) in quotes.items()}
    requirement = InformationRequirement(kind="change", subject="harbor segment revenue",
                                         periods=("2023", "2024"), scope="derived")
    slot = InformationSlot(requirement, (SectionTarget("northwind-doc", "item_7"),), check_measurement_scope=True)
    valid = BoundDifference(left=DifferenceValue(finding_id="early", value="$40 million"),
                            right=DifferenceValue(finding_id="late", value="$31 million"))
    wrong_measure = valid.model_copy(update={"left": DifferenceValue(finding_id="total", value="$75 million")})
    wrong_year = valid.model_copy(update={"right": DifferenceValue(finding_id="late", value="$40 million")})
    assert slot.binds_derived_operands(valid, findings)
    assert "$9,000,000" in difference_statement(valid, findings)
    assert not slot.binds_derived_operands(wrong_measure, findings)
    assert not slot.binds_derived_operands(wrong_year, findings)
    mislabeled = "Harbor segment revenue was $75 million in 2023."
    assert slot.misattributes_segment_amount(mislabeled, (findings["total"],))
    with pytest.raises(FindingValidationError) as exc:
        _generic({"statement": mislabeled, "disposition": "partial", "refs": ["d1"]},
                 {"d1": findings["total"]}, (), slot.locations, aliases={"r1": slot})
    assert exc.value.issue.code == "unsupported_measurement_scope"
