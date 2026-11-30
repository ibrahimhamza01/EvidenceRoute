"""Hybrid retrieval stays on the shared retriever and still admits phrase-free evidence."""

import csv
from dataclasses import replace
from pathlib import Path

import pytest

from evidenceroute.ingestion.processor import chunk_sections, write_parquet
from evidenceroute.research.rlm import CorpusEnvironment
from evidenceroute.research.rlm.checkpoint import (
    CheckpointError, RetrievalCheckpoint, _require_same_retrieval,
    continue_research, create_checkpoint, load_checkpoint, save_checkpoint,
)
from evidenceroute.research.rlm.controller import ScriptedModelClient
from evidenceroute.research.rlm.corpus_research import CorpusLimits, execute_corpus_research
from evidenceroute.research.rlm.coverage import SectionTarget
from evidenceroute.research.rlm.discovery import DiscoverySpec, discover_research_plan
from evidenceroute.research.rlm.evidence_recovery import focused_semantic_read
from evidenceroute.research.rlm.obligations import InformationSlot
from evidenceroute.research.rlm.planning import (
    CompanyPartition, InformationRequirement, ResearchIntent, ResearchPlan, resolve_research_plan,
)
from evidenceroute.research.rlm.recursive import RecursiveResearch
from evidenceroute.research.rlm.retrieval_runtime import (
    RetrievalConfiguration, RetrievalConfigurationError, RetrievalOperationLimit,
    RetrievedHit, fair_order,
)
from evidenceroute.research.rlm.spans import passage_spans
from evidenceroute.research.rlm.tools import CorpusToolDispatcher
from evidenceroute.retrieval import ChunkFilter
from evidenceroute.retrieval.hybrid import FusedHit
from evidenceroute.schemas import Chunk, Filing, Section


class _ScriptedHybrid:
    def __init__(self, hits):
        self.hits = hits
        self.filters = []

    def search_with_details(self, query, top_k=10, filters=None):
        self.filters.append(filters)
        matched = [hit for hit in self.hits if filters is None or filters.matches(hit.chunk)]
        return matched[:top_k]


def _snapshot(tmp_path: Path):
    manifest = tmp_path / "filings_manifest.csv"
    filings, sections = [], []
    texts = {
        ("ACME", "item_1"): "Authorized alpha supply overview.",
        ("ACME", "item_1a"): "Unauthorized alpha signal in the other section.",
        ("BETA", "item_1"): "Unauthorized beta signal in the other filing.",
        ("BETA", "item_1a"): "Authorized beta supply interruptions reduce output.\nThe acquired analytics platform expanded subscription sales.",
    }
    for ticker, year in (("ACME", 2024), ("BETA", 2023)):
        cik = "0000000001" if ticker == "ACME" else "0000000002"
        accession = f"{cik}-{year % 100:02d}-000001"
        document_id = f"{cik}_{accession}"
        url = f"https://www.sec.gov/Archives/edgar/data/{int(cik)}/{accession.replace('-', '')}/report.htm"
        filing = Filing(
            document_id=document_id, company_name=f"{ticker} Corp", ticker=ticker, cik=cik,
            accession_number=accession, form_type="10-K", fiscal_year=year,
            report_period_end=f"{year}-09-30", filing_date=f"{year}-11-01",
            primary_document="report.htm", source_url=url,
        )
        filings.append(filing)
        for section_id, name in (("item_1", "Business"), ("item_1a", "Risk Factors")):
            sections.append(Section(
                document_id=document_id, section_id=section_id, section_name=name,
                text=texts[ticker, section_id], source_url=url,
            ))
    rows = [filing.model_dump(mode="json", exclude_none=True) for filing in filings]
    with manifest.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    chunks = []
    for filing, group in ((filings[0], sections[:2]), (filings[1], sections[2:])):
        chunks.extend(chunk_sections(group, filing, max_chars=80, overlap_chars=0))
    write_parquet(sections, chunks, tmp_path)
    return manifest, tmp_path, filings, chunks


def test_fair_order_leads_with_the_stronger_filing_and_still_interleaves():
    def hit(document_id, chunk_id, score):
        return RetrievedHit(Chunk(
            chunk_id=chunk_id, document_id=document_id, company_name="Example", ticker="ZZ",
            fiscal_year=2024, section_id="item_1", section_name="Business", chunk_index=0,
            text="Recorded evidence.", char_start=0, char_end=18,
            source_url="https://www.sec.gov/Archives/example",
        ), score)

    ordered = fair_order([
        hit("aaa", "a1", 0.2), hit("aaa", "a2", 0.1),
        hit("zzz", "z1", 0.9), hit("zzz", "z2", 0.3),
    ])
    assert [item.chunk.chunk_id for item in ordered] == ["z1", "a1", "z2", "a2"]


def test_authorized_pairs_are_not_the_cartesian_product(tmp_path):
    manifest, directory, filings, chunks = _snapshot(tmp_path)
    environment = CorpusEnvironment(manifest_path=manifest, processed_dir=directory)
    allowed = frozenset({
        (filings[0].document_id, "item_1"),
        (filings[1].document_id, "item_1a"),
    })
    page = environment.search_chunks(
        "signal overview supply",
        filters=ChunkFilter(document_ids=[filing.document_id for filing in filings], section_ids=("item_1", "item_1a")),
        _allowed_sections=allowed,
    )
    found = {(hit.chunk.document_id, hit.chunk.section_id) for hit in page.items}
    assert found == allowed
    assert all("Unauthorized" not in hit.chunk.text for hit in page.items)


def test_semantic_candidate_reaches_span_delivery_without_the_query_phrase(tmp_path):
    manifest, directory, filings, chunks = _snapshot(tmp_path)
    semantic = next(chunk for chunk in chunks if "analytics platform" in chunk.text)
    lexical = next(chunk for chunk in chunks if "supply interruptions" in chunk.text)
    retriever = _ScriptedHybrid([
        FusedHit(semantic, 0.4, ranks={"dense": 1, "bm25": 5}),
        FusedHit(lexical, 0.2, ranks={"bm25": 1}),
    ])
    environment = CorpusEnvironment(
        manifest_path=manifest, processed_dir=directory,
        retrieval=RetrievalConfiguration(mode="hybrid"), retriever=retriever,
    )
    question = "What supply interruptions does the filing disclose?"
    intent = ResearchIntent(
        company_selection="explicit", companies=(semantic.ticker,), fiscal_years=(semantic.fiscal_year,),
        section_ids=(semantic.section_id,), objective="review", topic="Supply interruptions",
        comprehensive=False, inferred_fields=(), question=question,
        information_requirements=(InformationRequirement(kind="description", subject="subscription sales"),),
    )
    pair = SectionTarget(semantic.document_id, semantic.section_id)
    plan = ResearchPlan(intent, (semantic.ticker,), (CompanyPartition(semantic.ticker, question, (pair,)),), ())
    spec = DiscoverySpec(topic="Supply interruptions", phrases=("supply interruptions",), max_candidates_per_section=4)
    scan = discover_research_plan(environment, plan, spec, max_chunks=20, max_pages=8)
    candidates = scan.sections[0].candidates
    semantic_hits = [hit for hit in candidates if hit.semantic]
    assert semantic_hits and semantic_hits[0].chunk_id == semantic.chunk_id
    assert "supply interruptions" not in environment.get_chunk(semantic.chunk_id).text.casefold()
    assert semantic_hits[0].matching_span_ids
    assert set(semantic_hits[0].matching_span_ids) <= set(passage_spans(semantic.text))
    assert any(hit.chunk_id == lexical.chunk_id and not hit.semantic for hit in candidates)
    slot = InformationSlot(intent.information_requirements[0], (pair,))
    recovery = focused_semantic_read(environment, (slot,), (pair,), {})
    assert recovery is not None and recovery.chunk_id == semantic.chunk_id
    delivered = CorpusToolDispatcher(environment, max_response_bytes=4000, include_spans=True).dispatch(
        "get_spans", {"chunk_id": recovery.chunk_id, "span_ids": list(recovery.spans)},
    )
    assert "analytics platform" in delivered.content
    assert any(call is not None and call.document_ids == (semantic.document_id,) for call in retriever.filters)
    assert all(
        call is None or call.document_ids is None or set(call.document_ids) <= {semantic.document_id}
        for call in retriever.filters
    )


@pytest.mark.parametrize("rerank", (False, True))
def test_hybrid_checkpoint_round_trip_resumes_with_phrase_free_candidates(tmp_path, monkeypatch, rerank):
    manifest, directory, _, chunks = _snapshot(tmp_path)
    semantic = next(chunk for chunk in chunks if "analytics platform" in chunk.text)
    lexical = next(chunk for chunk in chunks if "supply interruptions" in chunk.text)
    retriever = _ScriptedHybrid([
        FusedHit(semantic, 0.4, ranks={"dense": 1}),
        FusedHit(lexical, 0.2, ranks={"bm25": 1}),
    ])
    if rerank:
        import numpy as np

        class Scorer:
            model_id = "test-checkpoint-reranker"

            def score(self, query, passages):
                return np.array([0.9 if "analytics" in text else 0.1 for text in passages])

        monkeypatch.setattr("evidenceroute.research.rlm.environment.SentenceTransformerCrossEncoder",
                            lambda *args, **kwargs: Scorer())
    corpus = CorpusEnvironment(
        manifest_path=manifest, processed_dir=directory,
        retrieval=RetrievalConfiguration(mode="hybrid", rerank=rerank), retriever=retriever,
    )
    intent = ResearchIntent(
        question="How did the platform affect subscription sales?",
        company_selection="explicit", companies=(semantic.ticker,), fiscal_years=(semantic.fiscal_year,),
        section_ids=(semantic.section_id,), objective="review", topic="Subscription sales",
        comprehensive=False, inferred_fields=(),
        information_requirements=(InformationRequirement(kind="description", subject="subscription sales"),),
    )
    plan = resolve_research_plan(intent, corpus)
    spec = DiscoverySpec(topic=intent.topic, phrases=("supply interruptions",), max_candidates_per_section=2)
    limits = CorpusLimits(max_batches=1, max_provider_attempts=8, max_reported_tokens=40_000,
                          max_corpus_attempts=6, max_delegations=1, max_partitions=1, deadline_seconds=30.0)

    def unused_model(_):
        pytest.fail("Discovery-only execution should not call a model.")

    initial = execute_corpus_research(
        plan, RecursiveResearch(corpus, unused_model), limits=limits.model_copy(update={"max_batches": 0}),
        discovery=spec,
    )
    checkpoint = create_checkpoint(corpus, initial)
    scan = checkpoint.discovery_cache
    assert scan is not None and checkpoint.retrieval.mode == "hybrid"
    row, = scan.sections
    assert len(row.candidates) == 2 and row.matched_chunks == 1
    hit, = (candidate for candidate in row.candidates if candidate.semantic)
    assert hit.chunk_id == semantic.chunk_id and not hit.terms and hit.matching_span_ids
    assert spec.phrases[0] not in semantic.text.casefold()

    path = tmp_path / "hybrid-checkpoint.json"
    save_checkpoint(path, checkpoint)
    loaded = load_checkpoint(path, corpus)
    assert loaded == checkpoint

    if rerank:
        assert loaded.retrieval.reranker_model_id == "test-checkpoint-reranker"
        assert dict(hit.ranks)["dense"] == 1 and dict(hit.ranks)["fused"] >= 1
        window = next(query for query in hit.queries if query.method == "ranking")
        assert window.passage_rank == 1 and window.passage_score > 0
        assert "analytics platform" in " ".join(semantic.text[slice(*map(int, span.split(":")))]
                                                 for span in window.span_ids)

    # A legacy or lexical cache still cannot exceed the lexical inventory.
    for retrieval in (None, RetrievalCheckpoint(mode="lexical")):
        save_checkpoint(path, loaded.model_copy(update={"retrieval": retrieval}))
        with pytest.raises(CheckpointError, match="invalid (candidate inventory|cross-encoder ranking metadata)"):
            load_checkpoint(path, corpus)

    lexical_corpus = CorpusEnvironment(manifest_path=manifest, processed_dir=directory)
    lexical_result = execute_corpus_research(
        plan, RecursiveResearch(lexical_corpus, unused_model), limits=initial.limits, discovery=spec,
    )
    lexical_checkpoint = create_checkpoint(lexical_corpus, lexical_result)
    lexical_row, = lexical_checkpoint.discovery_cache.sections
    assert len(lexical_row.candidates) == lexical_row.matched_chunks == 1
    save_checkpoint(path, lexical_checkpoint)
    assert load_checkpoint(path, lexical_corpus) == lexical_checkpoint

    smaller_budget = spec.model_copy(update={"max_candidates_per_section": 1})
    save_checkpoint(path, loaded.model_copy(update={
        "discovery": smaller_budget, "discovery_cache": replace(scan, discovery=smaller_budget),
    }))
    with pytest.raises(CheckpointError, match="invalid candidate inventory"):
        load_checkpoint(path, corpus)

    bad_rows = (
        (replace(row, candidates=(hit, hit)), "invalid candidate inventory"),
        (replace(row, matched_chunks=0), "invalid candidate inventory"),
        (replace(row, candidates=(replace(hit, matching_span_ids=("0:1",)),)), "outside its canonical section"),
        (replace(row, candidates=(replace(hit, chunk_id=next(
            chunk.chunk_id for chunk in chunks if chunk.document_id != semantic.document_id
        )),)), "outside its canonical section"),
    )
    for changed, error in bad_rows:
        save_checkpoint(path, loaded.model_copy(update={"discovery_cache": replace(scan, sections=(changed,))}))
        with pytest.raises(CheckpointError, match=error):
            load_checkpoint(path, corpus)

    claim = semantic.text.strip()
    span = next(span for span, (first, last) in passage_spans(semantic.text).items()
                if semantic.text[first:last] == claim)
    finding = {"claim": claim, "analysis_status": "analyzed",
               "evidence": [{"chunk_id": hit.chunk_id, "span_id": span}],
               "requirement_assessments": [{"requirement_id": "r1", "entailment": "supports",
                                            "rationale": "The passage states the platform's effect on sales."}]}

    def resume_model(invocation):
        if invocation.depth:
            return ScriptedModelClient([{"type": "tool", "name": "submit_findings",
                                         "arguments": {"findings": [finding], "sufficiency": "sufficient"}}])
        return ScriptedModelClient([{"type": "tool", "name": "synthesize_research", "arguments": {
            "conclusions": [{"statement": claim, "disposition": "answered", "refs": ["d1"]}],
        }}])

    resumed = continue_research(loaded, RecursiveResearch(corpus, resume_model), limits=limits)
    assert len(resumed.runs) == 2 and resumed.discovery_cache == scan
    assert resumed.current_usage.lexical_chunks_scanned == 0
    assert resumed.publication.answer_disposition == "answered"
    assert {ref.chunk_id for ref in resumed.publication.answer_citations} == {semantic.chunk_id}
    save_checkpoint(path, resumed)
    assert load_checkpoint(path, corpus) == resumed


def test_hybrid_failure_is_not_replaced_with_lexical_search(tmp_path, monkeypatch):
    manifest, directory, *_ = _snapshot(tmp_path)

    def unavailable(*args, **kwargs):
        raise RuntimeError("embedding weights unavailable")

    monkeypatch.setattr("evidenceroute.retrieval.dense.SentenceTransformerEmbedder", unavailable)
    environment = CorpusEnvironment(
        manifest_path=manifest, processed_dir=directory,
        retrieval=RetrievalConfiguration(mode="hybrid", index_path=str(tmp_path / "index")),
    )
    with pytest.raises(RetrievalConfigurationError, match="not replaced with lexical search"):
        environment.prepare_retrieval()
    with pytest.raises(RetrievalConfigurationError, match="not replaced with lexical search"):
        environment.search_chunks("supply")


def test_reranking_requires_hybrid_retrieval(tmp_path):
    manifest, directory, *_ = _snapshot(tmp_path)
    environment = CorpusEnvironment(
        manifest_path=manifest, processed_dir=directory,
        retrieval=RetrievalConfiguration(mode="lexical", rerank=True),
    )
    with pytest.raises(RetrievalConfigurationError, match="requires hybrid"):
        environment.search_chunks("supply")


def test_repeated_query_reuses_the_embedding_and_the_result_cache(tmp_path):
    manifest, directory, filings, _ = _snapshot(tmp_path)
    environment = CorpusEnvironment(
        manifest_path=manifest, processed_dir=directory,
        retrieval=RetrievalConfiguration(
            mode="hybrid", embedder="hashing", index_path=str(tmp_path / "hash-index"), candidate_k=5,
        ),
    )
    identity = environment.prepare_retrieval()
    assert identity.mode == "hybrid" and identity.reranking_mode == "none"
    assert identity.index_reused is False
    query = "acquired analytics platform subscription sales"
    first = environment.search_chunks(query, filters=ChunkFilter(document_ids=filings[1].document_id), limit=2)
    embedder = environment._prepared_retriever.retrievers["dense"].embedder
    calls = embedder.query_calls
    second = environment.search_chunks(query, filters=ChunkFilter(document_ids=filings[1].document_id), limit=2)
    other = environment.search_chunks(
        query, filters=ChunkFilter(document_ids=filings[0].document_id, section_ids="item_1"), limit=1,
    )
    assert [hit.chunk.chunk_id for hit in first.items] == [hit.chunk.chunk_id for hit in second.items]
    assert embedder.query_calls == calls
    assert environment.retrieval_cache_hits >= 1
    assert embedder.query_hits >= 1
    assert other.total >= 0
    environment._prepared_retriever.retrievers["dense"].close()
    environment.retrieval_identity = None
    environment._prepared_retriever = None
    again = environment.prepare_retrieval()
    assert again.index_reused is True
    environment._prepared_retriever.retrievers["dense"].close()


def test_retrieval_operation_ceiling_stops_hybrid_search(tmp_path):
    manifest, directory, filings, _ = _snapshot(tmp_path)
    environment = CorpusEnvironment(
        manifest_path=manifest, processed_dir=directory,
        retrieval=RetrievalConfiguration(
            mode="hybrid", embedder="hashing", index_path=str(tmp_path / "limit-index"), max_operations=1,
        ),
    )
    environment.search_chunks("sales", filters=ChunkFilter(document_ids=filings[1].document_id), limit=1)
    with pytest.raises(RetrievalOperationLimit, match="not replaced"):
        environment.search_chunks("overview", filters=ChunkFilter(document_ids=filings[0].document_id), limit=1)


def test_checkpoint_retrieval_configuration_is_optional_and_must_match(tmp_path):
    manifest, directory, *_ = _snapshot(tmp_path)
    lexical = CorpusEnvironment(manifest_path=manifest, processed_dir=directory)
    recorded = RetrievalCheckpoint.model_validate({"mode": "lexical"})
    assert recorded.reranking_mode == "none" and recorded.embedding_model is None

    class _Saved:
        retrieval = None

    _require_same_retrieval(_Saved(), lexical)
    hybrid = CorpusEnvironment(
        manifest_path=manifest, processed_dir=directory,
        retrieval=RetrievalConfiguration(mode="hybrid", embedder="hashing", index_path=str(tmp_path / "saved-index")),
    )
    with pytest.raises(CheckpointError, match="cannot continue with hybrid"):
        _require_same_retrieval(_Saved(), hybrid)
    hybrid.prepare_retrieval()

    class _HybridSaved:
        retrieval = RetrievalCheckpoint(
            mode="hybrid", embedding_model=hybrid.retrieval_identity.embedding_model,
            index_identity=hybrid.retrieval_identity.index_identity, reranking_mode="none",
        )

    _require_same_retrieval(_HybridSaved(), hybrid)


def test_real_sentence_transformer_index_is_reused():
    root = Path(__file__).resolve().parents[2]
    index = root / "data/indexes/full-v1"
    chunks = root / "data/processed/full-v1/chunks.parquet"
    if not index.exists() or not chunks.exists():
        pytest.skip("canonical full-v1 index is not built")
    environment = CorpusEnvironment(retrieval=RetrievalConfiguration(mode="hybrid", index_path=str(index)))
    identity = environment.prepare_retrieval()
    assert identity.index_reused is True
    assert "BAAI/bge-small-en-v1.5" in identity.embedding_model
    assert identity.reranking_mode == "none"
    query = "contribution of an acquired business to total revenue"
    page = environment.search_chunks(
        query, filters=ChunkFilter(tickers="CSCO", fiscal_years=2024, section_ids="item_7"), limit=3,
    )
    assert page.items
    assert all(hit.chunk.ticker == "CSCO" and hit.chunk.fiscal_year == 2024 for hit in page.items)
    assert all(hit.chunk.section_id == "item_7" for hit in page.items)
    ranks = dict(environment.retrieval_ranks_for(query, page.items[0].chunk.chunk_id))
    assert "dense" in ranks and "bm25" in ranks and "fused" in ranks
    environment._prepared_retriever.retrievers["dense"].close()


def test_reranked_pool_survives_selection_and_keeps_coverage_and_provenance(tmp_path, monkeypatch):
    import json

    import numpy as np

    from evidenceroute.research.rlm.adaptive_scope import QuestionFocus, _rank_probe_passages
    from evidenceroute.research.rlm.scoped import ScopedCorpus
    from evidenceroute.research.rlm.tools import EvidenceRef

    manifest, directory, _, chunks = _snapshot(tmp_path)
    direct = next(chunk for chunk in chunks if "interruptions" in chunk.text)
    relevant = next(chunk for chunk in chunks if "analytics platform" in chunk.text)
    other_source = next(chunk for chunk in chunks if chunk.ticker == "ACME" and chunk.section_id == "item_1")
    fused = [
        FusedHit(direct, 0.03, {"bm25": 1, "dense": 1}),
        FusedHit(relevant, 0.02, {"dense": 2}),
        FusedHit(other_source, 0.01, {"bm25": 2}),
    ]

    class Scorer:
        model_id = "test-cross-encoder"
        calls = []

        def score(self, query, passages):
            self.calls.append((query, tuple(passages)))
            return np.array([-1 if "analytics platform" in text else -5 for text in passages])

    scorer = Scorer()
    monkeypatch.setattr("evidenceroute.research.rlm.environment.SentenceTransformerCrossEncoder",
                        lambda *args, **kwargs: scorer)
    config = RetrievalConfiguration(mode="hybrid", rerank=True, candidate_k=3)
    env = CorpusEnvironment(manifest_path=manifest, processed_dir=directory, retrieval=config,
                            retriever=_ScriptedHybrid(fused))
    question = "What disrupted supply and changed subscription sales?"
    pair = SectionTarget(relevant.document_id, relevant.section_id)
    other = SectionTarget(other_source.document_id, other_source.section_id)
    filters = ChunkFilter(document_ids=(pair.document_id,), section_ids=(pair.section_id,))

    assert env.search_chunks(question, filters=filters, limit=2).items[0].chunk == relevant
    assert dict(env.retrieval_ranks_for(question, relevant.chunk_id)) == {"dense": 2, "fused": 2, "reranked": 1}
    assert dict(env.retrieval_ranks_for(question, direct.chunk_id)) == {
        "bm25": 1, "dense": 1, "fused": 1, "reranked": 2,
    }
    broader = env.search_chunks(question, limit=2)
    assert [result.chunk for result in broader.items] == [relevant, other_source]
    assert len(scorer.calls) == 2
    assert scorer.calls[-1][1] == (other_source.text,)
    assert env.search_chunks(question, limit=2) == broader
    assert env.reranking_telemetry.pairs_scored == 3
    assert env.reranking_telemetry.cache_hits == 5

    intent = ResearchIntent(
        company_selection="explicit", companies=(relevant.ticker,), fiscal_years=(relevant.fiscal_year,),
        section_ids=(relevant.section_id,), objective="review", topic=question,
        comprehensive=False, inferred_fields=(), question=question,
    )
    plan = ResearchPlan(intent, (relevant.ticker,), (CompanyPartition(relevant.ticker, question, (pair,)),), ())
    spec = DiscoverySpec(topic=question, phrases=("supply interruptions",), max_candidates_per_section=2)
    scan = discover_research_plan(env, plan, spec, max_chunks=20, max_pages=8)
    assert [hit.chunk_id for hit in scan.sections[0].candidates] == [relevant.chunk_id, direct.chunk_id]

    focus = QuestionFocus.from_question(question, spec.phrases)
    scoped_hits = env.search_chunks(question, filters=filters, limit=2).items
    probed, _, direct_terms = _rank_probe_passages(
        list(scoped_hits), focus, set(focus.phrases), retain_semantic=True, corpus=env, query=question,
    )
    assert [hit.chunk_id for hit in probed] == [relevant.chunk_id, direct.chunk_id]
    assert direct_terms == {"supply interruption"}
    slot = InformationSlot(InformationRequirement(kind="description", subject="subscription sales"), (pair,))
    recovery = focused_semantic_read(env, (slot,), (pair,), {})
    assert recovery.chunk_id == relevant.chunk_id
    assert set(recovery.spans) <= set(passage_spans(relevant.text))

    dispatcher = CorpusToolDispatcher(ScopedCorpus(env, (pair, other)), max_response_bytes=4000,
                                      include_spans=True, candidate_search=True)
    response = dispatcher.dispatch("search_chunks", {"query": question, "limit": 2})
    first, second = json.loads(response.content)["result"]["items"]
    assert first["source"]["chunk_id"] == relevant.chunk_id
    assert second["source"]["chunk_id"] == other_source.chunk_id
    snippet = dispatcher.dispatch("get_spans", {"chunk_id": relevant.chunk_id, "span_ids": first["span_ids"]})
    assert snippet.evidence == (EvidenceRef.from_chunk(relevant),)
    for span, quote in json.loads(snippet.content)["result"]["spans"].items():
        start, end = passage_spans(relevant.text)[span]
        section = env.get_section(pair.document_id, pair.section_id)
        assert section.text[relevant.char_start + start:relevant.char_start + end] == quote

    plain = CorpusEnvironment(manifest_path=manifest, processed_dir=directory,
                              retrieval=config.model_copy(update={"rerank": False}),
                              retriever=_ScriptedHybrid(fused))
    assert plain.search_chunks(question, filters=filters, limit=2).items[0].chunk == direct
    assert plain.reranking_telemetry is None


def test_reranking_window_keeps_adjacent_canonical_spans_and_reuses_scores():
    import numpy as np

    from evidenceroute.research.rlm.retrieval_runtime import CachedCrossEncoder, bounded_evidence_window

    text = ("Sales figures and reasons are detailed separately. "
            "Administrative notes follow. Page intentionally left blank. "
            "Prices rose after supply contracted. This raised revenue by 5 percent.")
    query = "Why did prices rise?"

    class Scorer:
        model_id = "test-window-cross-encoder"

        def score(self, query, passages):
            return np.array([len(passage) if "contracted" in passage else -1 for passage in passages])

    scorer = CachedCrossEncoder(Scorer())
    selected = bounded_evidence_window(text, query=query, scorer=scorer)
    assert selected == bounded_evidence_window(text, query=query, scorer=scorer)
    excerpts = [text[slice(*passage_spans(text)[span])] for span in selected]
    assert "Prices rose after supply contracted." in excerpts
    assert "This raised revenue by 5 percent." in excerpts
    assert 1 <= scorer.telemetry.pairs_scored <= 4
    assert scorer.telemetry.batches == 1


def test_reranked_checkpoint_compatibility_and_failed_scoring(tmp_path, monkeypatch):
    import numpy as np

    from evidenceroute.research.rlm.checkpoint import _retrieval_checkpoint
    from evidenceroute.research.rlm.retrieval_runtime import RetrievalDeadline
    from evidenceroute.retrieval.rerank import RerankerError

    manifest, directory, _, chunks = _snapshot(tmp_path)

    class Scorer:
        model_id = "test-model"

        def score(self, query, passages):
            return np.array([np.nan] * len(passages))

    monkeypatch.setattr("evidenceroute.research.rlm.environment.SentenceTransformerCrossEncoder", lambda *args, **kwargs: Scorer())
    config = RetrievalConfiguration(mode="hybrid", rerank=True)
    env = CorpusEnvironment(manifest_path=manifest, processed_dir=directory, retrieval=config,
                            retriever=_ScriptedHybrid([FusedHit(chunks[0], 0.01, {"bm25": 1})]))
    with pytest.raises(RetrievalDeadline):
        env.search_chunks("supply", _expired=lambda: True)
    assert env.retrieval_identity is None
    with pytest.raises(RerankerError, match="non-finite"):
        env.search_chunks("supply")
    assert not env.retrieval_log
    recorded = _retrieval_checkpoint(env)
    loaded = RetrievalCheckpoint.model_validate_json(recorded.model_dump_json(), strict=True)
    assert loaded == recorded
    assert loaded.reranking_telemetry.pairs_scored == 0

    class Saved:
        retrieval = loaded

    _require_same_retrieval(Saved(), env)
    for change, message in (({"rerank": False}, "reranking mode"), ({"candidate_k": 49}, "candidate depth")):
        mismatch = CorpusEnvironment(manifest_path=manifest, processed_dir=directory,
                                     retrieval=config.model_copy(update=change))
        with pytest.raises(CheckpointError, match=message):
            _require_same_retrieval(Saved(), mismatch)
    Saved.retrieval = loaded.model_copy(update={"reranker_model_id": "different-model"})
    with pytest.raises(CheckpointError, match="reranker model identity"):
        _require_same_retrieval(Saved(), env)


def test_deadline_stops_new_batches_and_keeps_completed_scores():
    import numpy as np

    from evidenceroute.research.rlm.retrieval_runtime import CachedCrossEncoder, RetrievalDeadline

    class Scorer:
        model_id = "test-batching"
        calls = 0

        def score(self, query, passages):
            self.calls += 1
            return np.arange(len(passages))

    model = Scorer()
    scorer = CachedCrossEncoder(model, batch_size=2)
    passages = ["one", "two", "three", "four"]
    with pytest.raises(RetrievalDeadline):
        scorer.score("question", passages, expired=lambda: model.calls >= 1)
    assert scorer.telemetry.pairs_scored == 2
    assert model.calls == 1
    assert scorer.score("question", passages).tolist() == [0, 1, 0, 1]
    assert scorer.telemetry.pairs_scored == 4
    assert scorer.telemetry.cache_hits == 2
