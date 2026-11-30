"""Preflight or explicitly authorize one recorded RLM experiment configuration."""

import argparse
from datetime import datetime, timezone
from hashlib import sha256
from importlib.metadata import version
import json
import os
from pathlib import Path
import subprocess
import sys
from time import monotonic


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
CATALOG = HERE / "rlm_experiments.json"


def git(root, *args):
    return subprocess.check_output(["git", "--no-optional-locks", "-C", str(root), *args], text=True).strip()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, data):
    with path.open("x", encoding="utf-8") as output:
        json.dump(data, output, indent=2, ensure_ascii=False)
        output.write("\n")


def sha256_file(path):
    return sha256(path.read_bytes()).hexdigest()


def output_directory(path, source_root):
    directory = path.resolve()
    if source_root != ROOT and directory.is_relative_to(source_root):
        raise ValueError("Use an output directory outside the historical checkout.")
    if directory.is_relative_to(ROOT) and not directory.is_relative_to(ROOT / ".rlm-runs"):
        raise ValueError("Use an output directory outside the repository or under .rlm-runs/.")
    if directory == ROOT / ".rlm-runs":
        raise ValueError("Use a new per-run directory inside .rlm-runs/.")
    return directory


def provider_environment(provider):
    env = os.environ.copy()
    env.update(BEDROCK_MODEL_ID=provider["model"], BEDROCK_REGION=provider["region"],
               CLAUDE_TIMEOUT_SECONDS=str(provider["timeout_seconds"]),
               CLAUDE_MAX_OUTPUT_TOKENS=str(provider["max_output_tokens"]),
               CLAUDE_MAX_RETRIES=str(provider["max_retries"]))
    for key in ("temperature", "top_p"):
        name = "CLAUDE_" + key.upper()
        if provider[key] is None:
            env.pop(name, None)
        else:
            env[name] = str(provider[key])
    return env


def question_setup(config):
    from evidenceroute.research.rlm.budget import FinalizationPolicy, SharedBudget, SharedLimits
    from evidenceroute.research.rlm.controller import RootLimits
    from evidenceroute.research.rlm.corpus_research import CorpusLimits
    from evidenceroute.research.rlm.interpretation import InterpretationLimits

    overall = CorpusLimits.model_validate(config["overall_limits"])
    interpretation = InterpretationLimits.model_validate(config["interpretation_limits"])
    shared = SharedLimits.model_validate(config["shared_limits"])
    local = RootLimits.model_validate(config["local_limits"])
    finalization = FinalizationPolicy.model_validate(config["finalization"])
    budget = SharedBudget(shared, finalization=finalization)
    with budget.invocation_allocation(root=True):
        if budget.active_allocation.investigation_left < config["max_groups"]:
            raise ValueError("The tree allowance cannot admit the configured number of groups.")
    if (shared.max_provider_attempts + interpretation.max_provider_attempts > overall.max_provider_attempts
            or shared.max_reported_tokens + interpretation.max_tokens > overall.max_reported_tokens):
        raise ValueError("The overall allowance does not cover interpretation and the configured tree.")
    return overall, interpretation, shared, local, finalization


def run_question(config, corpus, setup, provider, directory):
    import boto3

    from evidenceroute.research.rlm.bedrock import BedrockConfig, BedrockConverseTransport, BedrockRootClient
    from evidenceroute.research.rlm.checkpoint import create_checkpoint, save_checkpoint
    from evidenceroute.research.rlm.interpretation import BedrockIntentInterpreter
    from evidenceroute.research.rlm.natural_language import research_question
    from evidenceroute.research.rlm.recursive import RecursiveResearch
    from evidenceroute.research.rlm.tools import observation_json, trace_data

    overall, interpretation, shared, local, finalization = setup
    transport = BedrockConverseTransport(boto3.Session(), region=provider["region"])
    bedrock = BedrockConfig.model_validate(provider)
    runner = RecursiveResearch(
        corpus, lambda _: BedrockRootClient(transport, config=bedrock),
        shared_limits=shared, local_limits=local, finalization=finalization,
        max_root_reinvestigation_calls=config["max_root_reinvestigation_calls"],
        comparative_capture=config["comparative_capture"],
    )
    research_started = monotonic()
    result = research_question(
        config["question"], runner, limits=overall, interpretation_limits=interpretation,
        interpreter_factory=lambda: BedrockIntentInterpreter(transport, config=bedrock),
        max_groups=config["max_groups"], detailed_trace=config["detailed_trace"],
    )
    report = {"mode": "live Bedrock", "independent_semantic_verification": False,
              "research_seconds": monotonic() - research_started, "result": result}
    if hasattr(result, "response"):
        report["response"] = result.response
    write_json(directory / "report.json", trace_data(json.loads(observation_json(report))))
    if result.research is not None:
        save_checkpoint(directory / "checkpoint.json", create_checkpoint(corpus, result))
    return 0 if result.research is not None and result.research.execution_status == "finished" else 1


def corpus_setup(config, stage, limits):
    from demo_rlm_comparative import DISCOVERY_PHRASES, GUIDANCE, ROOT_GUIDANCE
    from demo_rlm_plan import QUESTION, scripted_interpretation
    from evidenceroute.research.rlm.corpus_research import CorpusLimits
    from evidenceroute.research.rlm.discovery import DiscoverySpec
    from evidenceroute.research.rlm.planning import ResearchIntent, interpret_intent
    from evidenceroute.research.rlm.profiles import COMPARATIVE_PROFILES
    from evidenceroute.research.rlm.verification_records import VerificationLimits

    profile = COMPARATIVE_PROFILES[config["profile"]]
    if profile.model_dump(mode="json") != config["tree_configuration"]:
        raise ValueError("The selected revision's demo profile differs from the recorded configuration.")
    intent = interpret_intent(QUESTION, scripted_interpretation)
    discovery = DiscoverySpec.from_intent(intent, DISCOVERY_PHRASES)
    if (intent != ResearchIntent.model_validate(config["intent"])
            or discovery != DiscoverySpec.model_validate_json(json.dumps(config["discovery"]))):
        raise ValueError("The selected revision's demo scope or discovery settings differ from the historical settings.")
    limit_type = VerificationLimits if stage == "corpus-verify" else CorpusLimits
    return limit_type.model_validate(limits).model_dump(mode="json"), {
        "intent": intent.model_dump(mode="json"), "discovery": discovery.model_dump(mode="json"),
        "profile": profile.model_dump(mode="json"), "child_guidance": GUIDANCE, "root_guidance": ROOT_GUIDANCE,
    }


def run_corpus_demo(stage, settings, source, directory, checkpoint, provider, retrieval):
    verification = stage == "corpus-verify"
    limits_path = directory / "limits.json"
    write_json(limits_path, settings["pass_limits"])
    arguments = ["--live", "--limits-file", str(limits_path), "--save-checkpoint", str(directory / "checkpoint.json")]
    if verification:
        demo = "demo_rlm_verification.py"
        arguments += ["--outstanding", "--checkpoint", str(checkpoint)]
    else:
        demo = "demo_rlm_corpus_research.py"
        arguments += ["--profile", settings["profile_name"]]
        if settings["detailed_trace"]:
            arguments.append("--trace")
        if checkpoint:
            arguments += ["--resume", str(checkpoint)]
    env = provider_environment(provider)
    env["PYTHONPATH"] = str(source / "Code/src")
    env["EVIDENCEROUTE_RETRIEVAL_MODE"] = retrieval.mode
    env["EVIDENCEROUTE_EMBEDDING_MODEL"] = retrieval.embedding_model
    if retrieval.index_path:
        env["EVIDENCEROUTE_INDEX_PATH"] = retrieval.index_path
    env["EVIDENCEROUTE_RERANK"] = "1" if retrieval.rerank else "0"
    env["EVIDENCEROUTE_CANDIDATE_K"] = str(retrieval.candidate_k)
    if retrieval.rerank:
        env["EVIDENCEROUTE_RERANKER_MODEL"] = retrieval.reranker_model
        for name, value in (("EVIDENCEROUTE_RERANKER_REVISION", retrieval.reranker_revision),
                            ("EVIDENCEROUTE_RERANKER_DEVICE", retrieval.reranker_device)):
            if value:
                env[name] = value
            else:
                env.pop(name, None)
    with (directory / "report.json").open("x") as output, (directory / "stderr.log").open("x") as errors:
        return subprocess.run([sys.executable, str(source / "Code/examples" / demo), *arguments],
                              cwd=source, env=env, stdout=output, stderr=errors).returncode


def _top_ids(corpus, query, top_k, *, filters=None):
    found = []
    offset = 0
    while len(found) < top_k:
        page = corpus.search_chunks(query, filters=filters, offset=offset, limit=min(10, top_k - len(found)))
        found.extend(page.items)
        if page.next_offset is None:
            break
        offset = page.next_offset
    return found


def compare_retrieval(catalog, args):
    """Compare retrieval and evidence selection locally on development questions."""
    from time import perf_counter

    from evidenceroute.research.rlm import CorpusEnvironment
    from evidenceroute.research.rlm.discovery import DiscoverySpec, discover_research_plan
    from evidenceroute.research.rlm.planning import (
        CompanyPartition, InformationRequirement, ResearchIntent, ResearchPlan,
    )
    from evidenceroute.research.rlm.coverage import SectionTarget
    from evidenceroute.research.rlm.evidence_recovery import focused_semantic_read
    from evidenceroute.research.rlm.obligations import InformationSlot
    from evidenceroute.research.rlm.retrieval_runtime import RetrievalConfiguration
    from evidenceroute.research.rlm.spans import passage_spans
    from evidenceroute.research.rlm.tools import observation_json
    from evidenceroute.retrieval.tokenization import tokenize

    from evidenceroute.retrieval import ChunkFilter

    top_k, gold_path = args.top_k, args.gold
    filters = ChunkFilter(tickers=args.ticker, fiscal_years=args.fiscal_year, section_ids=args.section)
    if type(top_k) is not int or not 1 <= top_k <= 50:
        raise ValueError("top-k must be an integer from 1 to 50.")
    questions = [item for key, item in catalog["questions"].items()
                 if not str(key).endswith("-v2") and (not args.question_id or key in args.question_id)]
    lexical = CorpusEnvironment(retrieval=RetrievalConfiguration(mode="lexical"))
    lexical_init = perf_counter()
    lexical.prepare_retrieval()
    lexical_init = perf_counter() - lexical_init
    hybrid = CorpusEnvironment(retrieval=RetrievalConfiguration(mode="hybrid", candidate_k=args.candidate_k))
    hybrid_init = perf_counter()
    identity = hybrid.prepare_retrieval()
    hybrid_init = perf_counter() - hybrid_init
    gold_rows = None
    from evidenceroute.evaluation.benchmark import gold_groups
    from evidenceroute.evaluation.metrics import recall_at_k

    gold_status = "No development gold file was available in this checkout, so recall was not computed."
    if gold_path is not None:
        import csv
        with gold_path.open(encoding="utf-8", newline="") as handle:
            gold_rows = list(csv.DictReader(handle))
        gold_status = f"Scored only catalog question ids in {gold_path}. Other rows, including any held-out questions, were ignored."

    rows = []
    pipeline = probe_chunk = None
    for config in questions:
        question = config["question"]
        lexical_started = perf_counter()
        lexical_hits = _top_ids(lexical, question, top_k, filters=filters)
        lexical_seconds = perf_counter() - lexical_started
        hybrid_started = perf_counter()
        hybrid_hits = _top_ids(hybrid, question, top_k, filters=filters)
        hybrid_seconds = perf_counter() - hybrid_started
        lexical_ids = [hit.chunk.chunk_id for hit in lexical_hits]
        hybrid_ids = [hit.chunk.chunk_id for hit in hybrid_hits]
        content = [token for token in tokenize(question) if len(token) > 3]
        phrase_free = []
        for hit in hybrid_hits:
            folded = hit.chunk.text.casefold()
            if content and not any(token in folded for token in content[:8]):
                phrase_free.append(hit.chunk.chunk_id)
        row = {
            "question_id": config["question_id"],
            "lexical_ids": lexical_ids,
            "hybrid_ids": hybrid_ids,
            "overlap": len(set(lexical_ids) & set(hybrid_ids)),
            "hybrid_without_question_tokens": phrase_free,
            "lexical_seconds": round(lexical_seconds, 4),
            "hybrid_seconds": round(hybrid_seconds, 4),
            "hybrid_ranks": {
                hit.chunk.chunk_id: dict(hybrid.retrieval_ranks_for(question, hit.chunk.chunk_id))
                for hit in hybrid_hits
            },
        }
        if gold_rows is not None:
            groups = gold_groups(gold_rows, config["question_id"])
            if groups:
                row["lexical_recall_at_k"] = recall_at_k(groups, lexical_ids, top_k)
                row["hybrid_recall_at_k"] = recall_at_k(groups, hybrid_ids, top_k)
        rows.append(row)
        if pipeline is None and hybrid_hits:
            probe_chunk = hybrid_hits[0].chunk
            pipeline = _pipeline_probe(hybrid, question, probe_chunk, DiscoverySpec, discover_research_plan,
                                       ResearchIntent, ResearchPlan, CompanyPartition, InformationRequirement,
                                       InformationSlot, SectionTarget, focused_semantic_read, passage_spans)
    report = {
        "provider_attempts": 0,
        "candidate_k": args.candidate_k,
        "top_k": top_k,
        "filters": filters.model_dump(mode="json", exclude_none=True),
        "reranking_mode": "none",
        "lexical_initialization_seconds": round(lexical_init, 4),
        "index_initialization_seconds": round(hybrid_init, 4),
        "retrieval": {
            "mode": identity.mode,
            "embedding_model": identity.embedding_model,
            "index_path": identity.index_path,
            "index_identity": identity.index_identity,
            "index_reused": identity.index_reused,
            "reranking_mode": identity.reranking_mode,
        },
        "gold": gold_status,
        "questions": rows,
        "evidence_pipeline": pipeline,
        "hybrid_operations": hybrid.retrieval_operations,
        "hybrid_cache_hits": hybrid.retrieval_cache_hits,
    }
    if args.rerank:
        hybrid._prepared_retriever.retrievers["dense"].close()
        reranked = CorpusEnvironment(retrieval=RetrievalConfiguration(
            mode="hybrid", rerank=True, candidate_k=args.candidate_k, reranker_device=args.reranker_device,
        ))
        report["reranker"] = reranked.prepare_retrieval()
        report["reranking_mode"] = "cross-encoder"
        for row, config in zip(rows, questions):
            question = config["question"]
            event_start = len(reranked.retrieval_log)
            started = perf_counter()
            hits = _top_ids(reranked, question, top_k, filters=filters)
            row["reranked_seconds"] = perf_counter() - started
            row["reranked_ids"] = [hit.chunk.chunk_id for hit in hits]
            row["reranked_events"] = [event.as_dict() for event in reranked.retrieval_log[event_start:]]
            if gold_rows is not None:
                groups = gold_groups(gold_rows, config["question_id"])
                if groups:
                    row["reranked_recall_at_k"] = recall_at_k(groups, row["reranked_ids"], top_k)
            before = reranked.reranking_telemetry
            started = perf_counter()
            repeated = _top_ids(reranked, question, top_k, filters=filters)
            row["repeat_seconds"] = perf_counter() - started
            row["repeat_scoring"] = reranked.reranking_telemetry.since(before)
            assert repeated == hits
        if probe_chunk is not None:
            report["reranked_evidence_pipeline"] = _pipeline_probe(
                reranked, questions[0]["question"], probe_chunk, DiscoverySpec, discover_research_plan,
                ResearchIntent, ResearchPlan, CompanyPartition, InformationRequirement,
                InformationSlot, SectionTarget, focused_semantic_read, passage_spans,
            )
        report["reranking_telemetry"] = reranked.reranking_telemetry
        report["reranked_operations"] = reranked.retrieval_operations
        reranked._prepared_retriever.retrievers["dense"].close()
    else:
        hybrid._prepared_retriever.retrievers["dense"].close()
    print(json.dumps(json.loads(observation_json(report)), indent=2))
    return 0


def _pipeline_probe(corpus, question, chunk, discovery_spec, discover, intent_type, plan_type, partition_type,
                    requirement_type, slot_type, target_type, focused_read, passage_spans):
    """Show a real hybrid hit entering candidate selection and a focused recovery read."""
    pair = target_type(chunk.document_id, chunk.section_id)
    intent = intent_type(
        company_selection="explicit", companies=(chunk.ticker,), fiscal_years=(chunk.fiscal_year,),
        section_ids=(chunk.section_id,), objective="review", topic=question,
        comprehensive=False, inferred_fields=(), question=question,
        information_requirements=(requirement_type(kind="description", subject=question[:100]),),
    )
    plan = plan_type(intent, (chunk.ticker,), (partition_type(chunk.ticker, question, (pair,)),), ())
    phrase = "exact phrase absent from this retrieved passage"
    spec = discovery_spec(topic=question, phrases=(phrase,), max_candidates_per_section=8)
    from time import perf_counter

    started = perf_counter()
    scan = discover(corpus, plan, spec, max_chunks=40, max_pages=8, deadline_seconds=30)
    discovery_seconds = perf_counter() - started
    semantic = [hit for row in scan.sections for hit in row.candidates if hit.semantic]
    shown = semantic[0] if semantic else None
    window_text = None
    if shown is not None:
        source = corpus.get_chunk(shown.chunk_id)
        spans = passage_spans(source.text)
        window_text = " ".join(source.text[slice(*spans[span])] for span in shown.matching_span_ids if span in spans)
    slot = slot_type(requirement_type(kind="description", subject=question[:100]), (pair,))
    recovery_started = perf_counter()
    deadline = {"expired": lambda: perf_counter() >= started + 30} if getattr(corpus, "passage_scorer", None) else {}
    recovery = focused_read(corpus, (slot,), (pair,), {}, **deadline)
    recovery_seconds = perf_counter() - recovery_started
    recovery_text = None
    provenance_verified = None
    if recovery and recovery.chunk_id:
        source = corpus.get_chunk(recovery.chunk_id)
        spans = passage_spans(source.text)
        from evidenceroute.research.rlm.tools import CorpusToolDispatcher

        delivered = CorpusToolDispatcher(corpus, max_response_bytes=4000, include_spans=True).dispatch(
            "get_spans", {"chunk_id": source.chunk_id, "span_ids": list(recovery.spans)},
        )
        excerpts = json.loads(delivered.content)["result"]["spans"]
        recovery_text = " ".join(excerpts[span] for span in recovery.spans)
        for span, excerpt in excerpts.items():
            start, end = spans[span]
            original = corpus.get_section(
                source.document_id, source.section_id, offset=source.char_start + start, limit=end - start,
            )
            assert original.text == excerpt
        provenance_verified = True
    return {
        "section": {"document_id": chunk.document_id, "section_id": chunk.section_id, "ticker": chunk.ticker},
        "semantic_candidate_ids": [hit.chunk_id for hit in semantic],
        "selected_candidates": [hit for row in scan.sections for hit in row.candidates],
        "discovery_seconds": discovery_seconds,
        "focused_recovery_seconds": recovery_seconds,
        "elapsed_seconds": perf_counter() - started,
        "stop_reason": scan.stop_reason,
        "provenance_verified": provenance_verified,
        "phrase_free_candidate": None if shown is None else {
            "chunk_id": shown.chunk_id,
            "exact_phrase_present": phrase.casefold() in corpus.get_chunk(shown.chunk_id).text.casefold(),
            "span_ids": list(shown.matching_span_ids),
            "window": window_text,
        },
        "focused_recovery": None if recovery is None else {
            "chunk_id": recovery.chunk_id, "span_ids": list(recovery.spans), "window": recovery_text,
        },
    }


def main(argv=None):
    catalog = read_json(CATALOG)
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    export = commands.add_parser("limits", help="Print an archived limits preset as JSON.")
    export.add_argument("name", choices=tuple(catalog["limits"]))
    replay = commands.add_parser("replay", help="Publish a saved checkpoint locally with zero provider requests.")
    replay.add_argument("checkpoint", type=Path)
    replay.add_argument("--source-root", type=Path, default=ROOT)
    run = commands.add_parser("run", help="Validate settings and local inputs. Add --live to execute one pass.")
    stages = catalog["full_corpus"]["stages"]
    run.add_argument("experiment", choices=(*catalog["questions"], *stages))
    run.add_argument("--source-root", type=Path, default=ROOT, help="Use this Git checkout's code and full-v1 corpus.")
    run.add_argument("--checkpoint", type=Path, help="Input checkpoint for continuation or outstanding review.")
    run.add_argument("--output-dir", type=Path, help="New per-run directory, required with --live.")
    run.add_argument("--live", action="store_true", help="Authorize this pass's Bedrock requests.")
    run.add_argument("--retrieval", choices=("lexical", "hybrid"), default="lexical",
                     help="Use the same questions and limits with lexical BM25 or shared hybrid retrieval.")
    compare = commands.add_parser(
        "compare-retrieval",
        help="Compare lexical and hybrid retrieval locally. Does not call Bedrock.",
    )
    compare.add_argument("--gold", type=Path, help="Optional development gold_evidence.csv. Held-out rows are not used.")
    for command in (run, compare):
        command.add_argument("--rerank", action="store_true", help="Use the shared BGE cross-encoder with hybrid retrieval.")
        command.add_argument("--candidate-k", type=int, default=50, help="Hybrid depth and maximum cross-encoder pool.")
        command.add_argument("--reranker-device", help="Cross-encoder device, for example cpu.")
    compare.add_argument("--top-k", type=int, default=10)
    compare.add_argument("--question-id", action="append", choices=tuple(key for key in catalog["questions"] if not key.endswith("-v2")))
    compare.add_argument("--ticker", action="append")
    compare.add_argument("--fiscal-year", action="append", type=int)
    compare.add_argument("--section", action="append")
    compare.add_argument("--source-root", type=Path, default=ROOT)
    args = parser.parse_args(argv)
    if args.command == "limits":
        print(json.dumps(catalog["limits"][args.name], indent=2))
        return 0
    if args.command == "run":
        if args.rerank and args.retrieval != "hybrid":
            parser.error("--rerank requires --retrieval hybrid.")
        stage = args.experiment
        if (stage in {"corpus-continue", "corpus-verify"}) != bool(args.checkpoint):
            parser.error("--checkpoint is required only for corpus-continue and corpus-verify.")
        if args.live != bool(args.output_dir):
            parser.error("--live and --output-dir must be supplied together.")

    source = args.source_root.resolve()
    try:
        if Path(git(source, "rev-parse", "--show-toplevel")).resolve() != source:
            raise ValueError("--source-root must be a Git checkout root.")
        if not (source / "Code/src/evidenceroute/research/rlm").is_dir():
            raise ValueError("The selected checkout has no RLM implementation.")
        sys.path[:0] = [str(source / "Code/src"), str(source / "Code/examples")]
        from evidenceroute.research.rlm import CorpusEnvironment
        from evidenceroute.research.rlm.bedrock import BedrockConfig
        from evidenceroute.research.rlm.checkpoint import load_checkpoint
        from evidenceroute.research.rlm.retrieval_runtime import RetrievalConfiguration
        from evidenceroute.research.rlm.tools import observation_json

        if args.command == "compare-retrieval":
            return compare_retrieval(catalog, args)

        revision = git(source, "rev-parse", "HEAD")
        dirty = bool(git(source, "status", "--porcelain", "--untracked-files=no", "--", "Code/src", "Code/examples"))
        retrieval_mode = getattr(args, "retrieval", "lexical")
        retrieval_options = {}
        if args.command == "run" and (args.rerank or args.candidate_k != 50):
            retrieval_options.update(rerank=args.rerank, candidate_k=args.candidate_k)
            if args.reranker_device:
                retrieval_options["reranker_device"] = args.reranker_device
        retrieval = RetrievalConfiguration(mode=retrieval_mode, **retrieval_options)
        corpus = CorpusEnvironment(retrieval=retrieval)
        prepare_now = args.command == "run" and (
            (not args.live and retrieval_mode == "hybrid")
            or (args.live and stage in catalog["questions"])
        )
        retrieval_started = monotonic()
        retrieval_identity = corpus.prepare_retrieval() if prepare_now else None
        retrieval_init_seconds = None if retrieval_identity is None else monotonic() - retrieval_started
        if corpus.snapshot_identity != catalog["corpus_identity"]:
            raise ValueError("The local corpus identity does not match the recorded full-v1 snapshot.")
        input_path = args.checkpoint.resolve() if args.checkpoint else None
        previous = load_checkpoint(input_path, corpus) if input_path else None
        if args.command == "replay":
            replayed = {
                "mode": "offline checkpoint replay", "provider_attempts": 0,
                "git_head": revision, "runtime_tracked_changes": dirty, "corpus_identity": corpus.snapshot_identity,
                "checkpoint": {"name": input_path.name, "sha256": sha256_file(input_path)},
                "recorded_usage": previous.combined_usage, "publication": previous.publication,
            }
            print(json.dumps(json.loads(observation_json(replayed)), indent=2, ensure_ascii=False))
            return 0
        provider = BedrockConfig.model_validate(catalog["provider"]).model_dump(mode="json")
        config = catalog["questions"].get(stage)
        if config:
            setup = question_setup(config)
            settings = {key: value for key, value in config.items()
                        if key not in {"git_head", "model", "region", "max_retries", "corpus_identity"}}
            budget_fields = ("overall_limits", "interpretation_limits", "shared_limits", "local_limits", "finalization")
            settings.update((field, limits.model_dump(mode="json")) for field, limits in zip(budget_fields, setup))
            if (config["model"], config["region"], config["max_retries"], config["corpus_identity"]) != (
                provider["model"], provider["region"], provider["max_retries"], corpus.snapshot_identity,
            ):
                raise ValueError("The question preset's provider or corpus differs from the catalog.")
            historical_head = config["git_head"]
            policy = "none"
        else:
            suite = catalog["full_corpus"]
            stage_config = stages[stage]
            limits, effective = corpus_setup(suite, stage, catalog["limits"][stage_config["limits"]])
            settings = {"pass_limits": limits, "profile_name": suite["profile"],
                        "detailed_trace": stage_config.get("detailed_trace", False), **effective}
            historical_head = suite["historical_git_head"]
            policy = stage_config.get("verification_policy", "none")
            if previous and (previous.plan.intent.model_dump(mode="json") != effective["intent"]
                             or previous.discovery is None
                             or previous.discovery.model_dump(mode="json") != effective["discovery"]):
                raise ValueError("The input checkpoint is not from the configured full-corpus experiment.")
        metadata = {
            "mode": "live Bedrock" if args.live else "offline preflight",
            "experiment": stage, "git_head": revision, "runtime_tracked_changes": dirty,
            "historical_git_head": historical_head,
            "revision_matches_historical_reference": revision == historical_head and not dirty,
            "harness_sha256": sha256_file(Path(__file__)), "catalog_sha256": sha256_file(CATALOG),
            "corpus_identity": corpus.snapshot_identity,
            "retrieval": {
                "mode": retrieval.mode,
                "embedding_model": None if retrieval_identity is None else retrieval_identity.embedding_model,
                "index_path": None if retrieval_identity is None else retrieval_identity.index_path,
                "index_identity": None if retrieval_identity is None else retrieval_identity.index_identity,
                "index_reused": None if retrieval_identity is None else retrieval_identity.index_reused,
                "reranking_mode": "cross-encoder" if retrieval.rerank else "none",
                "reranker_model_id": getattr(retrieval_identity, "reranker_model_id", None),
                "reranker_initialization_seconds": getattr(retrieval_identity, "reranker_initialization_seconds", None),
                "candidate_k": retrieval.candidate_k,
                "index_initialization_seconds": retrieval_init_seconds,
            },
            "provider": provider, "sdk_total_max_attempts": 1, "verification_policy": policy,
            "settings": settings,
            "input_checkpoint": {"name": input_path.name, "sha256": sha256_file(input_path)} if input_path else None,
            "python": sys.version.split()[0],
            "dependencies": {name: version(name) for name in ("boto3", "botocore", "pydantic", "pyarrow")},
        }
        if not args.live:
            print(json.dumps({**metadata, "provider_attempts": 0}, indent=2))
            return 0
        directory = output_directory(args.output_dir, source)
        directory.mkdir(mode=0o700, parents=True, exist_ok=False)
        metadata["started_utc"] = datetime.now(timezone.utc).isoformat()
        write_json(directory / "configuration.json", metadata)
        started = monotonic()
        exit_code = None
        try:
            exit_code = (run_question(config, corpus, setup, provider, directory) if config
                         else run_corpus_demo(stage, settings, source, directory, input_path, provider, retrieval))
        finally:
            wall = monotonic() - started
            checkpoint_path = directory / "checkpoint.json"
            report_path = directory / "report.json"
            summary = {"exit_code": exit_code, "elapsed_wall_seconds": wall,
                       "report": report_path.name if report_path.is_file() and report_path.stat().st_size else None,
                       "checkpoint": checkpoint_path.name if checkpoint_path.is_file() else None}
            if checkpoint_path.is_file():
                checkpoint = load_checkpoint(checkpoint_path, corpus)
                runs = checkpoint.verification_runs if stage == "corpus-verify" else checkpoint.runs
                start = (len(previous.verification_runs if stage == "corpus-verify" else previous.runs)
                         if previous else 0)
                summary["pass_usage"] = [item.usage for item in runs[start:]]
                summary["combined_usage"] = checkpoint.combined_usage
            report = read_json(report_path) if summary["report"] else {}
            if config and report:
                summary["pass_usage"] = [report["result"]["usage"]]
            summary["research_seconds"] = report.get("research_seconds")
            summary["retrieval"] = {
                "mode": corpus.retrieval_mode,
                "operations": corpus.retrieval_operations,
                "cache_hits": corpus.retrieval_cache_hits,
                "index_initialization_seconds": retrieval_init_seconds,
                "events": [entry.as_dict() for entry in corpus.retrieval_log],
                "reranking": getattr(corpus, "reranking_telemetry", None),
            }
            if not config and report:
                summary["retrieval"] = report.get("retrieval", summary["retrieval"])
            write_json(directory / "run-summary.json", json.loads(observation_json(summary)))
        print(directory)
        return exit_code
    except (OSError, ValueError, ImportError, subprocess.CalledProcessError, RuntimeError) as exc:
        if isinstance(exc, RuntimeError) and type(exc).__name__ != "RetrievalConfigurationError":
            raise
        parser.error(str(exc))


if __name__ == "__main__":
    raise SystemExit(main())
