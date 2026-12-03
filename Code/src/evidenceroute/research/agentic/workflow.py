"""Bounded, evidence-grounded agentic SEC research."""

import time
from uuid import uuid4

from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import InMemorySaver

from evidenceroute.schemas import ResearchResponse
from evidenceroute.research.budget import (
    ExecutionBudget,
    ExecutionLimits,
    BudgetedLLMClient,
    BudgetExceededError,
)
from evidenceroute.research.standard_rag import (
    generate_rag_answer,
    ABSTENTION_MESSAGE,
    BUDGET_ERROR_MESSAGE,
    SERVICE_ERROR_MESSAGE,
)
from evidenceroute.research.agentic.state import AgentState
from evidenceroute.research.agentic.planner import (
    create_research_plan,
)
from evidenceroute.research.agentic.tools import (
    SECTools,
    SearchRequest,
)


def build_research_workflow(
    tools,
    llm_client,
    *,
    budget,
    top_k=5,
    max_rounds=3,
    max_tool_calls=24,
    checkpointer=None,
):
    """Construct a bounded agentic research graph."""

    if not 1 <= top_k <= 20:
        raise ValueError("Invalid top_k")

    if not 1 <= max_rounds <= 5:
        raise ValueError("Invalid max_rounds")

    if max_tool_calls < 1:
        raise ValueError("Invalid tool call limit")

    client = BudgetedLLMClient(llm_client, budget)

    def check_time():
        if budget.elapsed_seconds >= budget.limits.max_seconds:
            raise BudgetExceededError("Execution time exhausted")

    def planner_node(state):
        start = time.perf_counter()

        try:
            plan = create_research_plan(
                state["question"],
                client,
            )

            return {
                "plan": plan,
                "status": "planned",
                "evidence": [],
                "completed_tasks": [],
                "missing_tasks": list(range(len(plan.tasks))),
                "task_attempts": {},
                "task_evidence": {},
                "errors": [],
                "iteration": 0,
                "tool_calls": 0,
                "trace": [{
                    "node": "planner",
                    "task_count": len(plan.tasks),
                    "latency_seconds": time.perf_counter() - start,
                }],
                "budget": budget.snapshot(),
            }

        except BudgetExceededError:
            return {
                "status": "budget_exhausted",
                "errors": ["Planning budget exhausted"],
                "budget": budget.snapshot(),
            }

    def research_node(state):
        start = time.perf_counter()

        evidence = {
            result.chunk.chunk_id: result
            for result in state.get("evidence", [])
        }

        attempts = dict(state.get("task_attempts", {}))
        task_evidence = dict(state.get("task_evidence", {}))
        errors = list(state.get("errors", []))
        trace = list(state.get("trace", []))

        tool_calls = state.get("tool_calls", 0)
        iteration = state.get("iteration", 0) + 1
        status = "researched"

        def invoke_tool(name, operation, *args, **kwargs):
            nonlocal tool_calls

            check_time()

            if tool_calls >= max_tool_calls:
                raise BudgetExceededError("Tool call limit reached")

            tool_calls += 1
            tool_start = time.perf_counter()

            try:
                result = operation(*args, **kwargs)

                trace.append({
                    "node": "tool",
                    "tool": name,
                    "status": "success",
                    "latency_seconds": (
                        time.perf_counter() - tool_start
                    ),
                })

                return result

            except Exception as exc:
                trace.append({
                    "node": "tool",
                    "tool": name,
                    "status": "error",
                    "error_type": type(exc).__name__,
                })
                raise

        for index in state.get("missing_tasks", []):
            task = state["plan"].tasks[index]

            attempts[index] = attempts.get(index, 0) + 1

            try:
                check_time()

                request = SearchRequest(
                    query=task.query,
                    top_k=min(
                        20,
                        top_k * attempts[index],
                    ),
                    tickers=task.tickers,
                    fiscal_years=task.fiscal_years,
                    section_ids=(
                        task.section_ids
                        if attempts[index] == 1
                        else None
                    ),
                )

                results = invoke_tool(
                    "search_chunks",
                    tools.search_chunks,
                    request,
                )

                # If a task returns no passages, discover
                # matching filings and sections.
                if not results and attempts[index] > 1:
                    filings = invoke_tool(
                        "get_filings",
                        tools.get_filings,
                        tickers=task.tickers,
                        fiscal_years=task.fiscal_years,
                    )

                    sections = invoke_tool(
                        "search_sections",
                        tools.search_sections,
                        request,
                    )

                    trace.append({
                        "node": "discovery",
                        "task_index": index,
                        "filing_count": len(filings),
                        "section_count": len(sections),
                    })

                    if sections:
                        section = sections[0]

                        results = invoke_tool(
                            "search_chunks",
                            tools.search_chunks,
                            SearchRequest(
                                query=task.query,
                                top_k=request.top_k,
                                tickers=task.tickers,
                                fiscal_years=task.fiscal_years,
                                document_ids=[
                                    section["document_id"]
                                ],
                                section_ids=[
                                    section["section_id"]
                                ],
                            ),
                        )

                ids = []

                for result in results:
                    chunk_id = result.chunk.chunk_id

                    evidence.setdefault(chunk_id, result)
                    ids.append(chunk_id)

                task_evidence[index] = list(
                    dict.fromkeys(
                        task_evidence.get(index, []) + ids
                    )
                )

                trace.append({
                    "node": "research",
                    "task_index": index,
                    "iteration": iteration,
                    "attempt": attempts[index],
                    "result_count": len(results),
                    "chunk_ids": ids,
                })

            except BudgetExceededError:
                status = "budget_exhausted"
                errors.append("Research execution limit reached")
                break

            except Exception as exc:
                errors.append(
                    f"Task {index}: {type(exc).__name__}"
                )

        completed = [
            index
            for index, ids in task_evidence.items()
            if ids
        ]

        missing = [
            index
            for index in range(len(state["plan"].tasks))
            if index not in completed
        ]

        trace.append({
            "node": "research_round",
            "iteration": iteration,
            "evidence_count": len(evidence),
            "missing_tasks": missing,
            "latency_seconds": time.perf_counter() - start,
        })

        return {
            "evidence": list(evidence.values()),
            "task_attempts": attempts,
            "task_evidence": task_evidence,
            "completed_tasks": sorted(completed),
            "missing_tasks": missing,
            "errors": errors,
            "trace": trace,
            "iteration": iteration,
            "tool_calls": tool_calls,
            "status": status,
            "budget": budget.snapshot(),
        }

    def synthesis_node(state):
        start = time.perf_counter()
        question = state["question"]
        evidence = state.get("evidence", [])
        missing = state.get("missing_tasks", [])
        trace = list(state.get("trace", []))

        if state.get("status") == "budget_exhausted":
            response = ResearchResponse(
                question=question,
                answer=BUDGET_ERROR_MESSAGE,
                strategy="agentic_rag",
                citations=[],
            )
            status = "budget_exhausted"

        elif not evidence:
            response = ResearchResponse(
                question=question,
                answer=ABSTENTION_MESSAGE,
                strategy="agentic_rag",
                citations=[],
            )
            status = "no_evidence"

        else:
            synthesis_question = (
                question
                + "\n\nResearch instructions: "
                + "Compare evidence across companies and years "
                + "where applicable. Explicitly acknowledge "
                + "missing or conflicting evidence. "
                + "Do not infer unsupported comparisons."
            )

            if missing:
                missing_queries = [
                    state["plan"].tasks[index].query
                    for index in missing
                ]

                synthesis_question += (
                    "\nResearch tasks without retrieved evidence: "
                    + repr(missing_queries)
                )

            response = generate_rag_answer(
                synthesis_question,
                evidence,
                client,
            ).model_copy(update={
                "question": question,
                "strategy": "agentic_rag",
            })

            if response.answer == BUDGET_ERROR_MESSAGE:
                status = "budget_exhausted"
            elif response.answer == SERVICE_ERROR_MESSAGE:
                status = "llm_error"
            elif not response.citations:
                status = "abstained"
            elif missing:
                status = "partial_evidence"
            else:
                status = "success"

        trace.append({
            "node": "synthesis",
            "status": status,
            "citation_count": len(response.citations),
            "latency_seconds": time.perf_counter() - start,
        })

        return {
            "response": response.model_dump(mode="json"),
            "answer": response.answer,
            "status": status,
            "trace": trace,
            "budget": budget.snapshot(),
        }

    def route_after_planning(state):
        if state.get("status") == "budget_exhausted":
            return "synthesis"

        return "research"

    def route_after_research(state):
        if state.get("status") == "budget_exhausted":
            return "synthesis"

        if (
            state.get("missing_tasks")
            and state["iteration"] < max_rounds
            and state["tool_calls"] < max_tool_calls
        ):
            return "research"

        return "synthesis"

    graph = StateGraph(AgentState)

    graph.add_node("planner", planner_node)
    graph.add_node("research", research_node)
    graph.add_node("synthesis", synthesis_node)

    graph.add_edge(START, "planner")

    graph.add_conditional_edges(
        "planner",
        route_after_planning,
        {
            "research": "research",
            "synthesis": "synthesis",
        },
    )

    graph.add_conditional_edges(
        "research",
        route_after_research,
        {
            "research": "research",
            "synthesis": "synthesis",
        },
    )

    graph.add_edge("synthesis", END)

    return graph.compile(checkpointer=checkpointer)


def run_agentic_rag(
    question,
    tools,
    llm_client,
    *,
    top_k=5,
    max_rounds=3,
    max_tool_calls=24,
    limits=None,
):
    """Execute one isolated agentic research request."""

    if not question.strip():
        raise ValueError("Question cannot be empty")

    budget = ExecutionBudget(
        limits=limits or ExecutionLimits()
    )

    checkpointer = InMemorySaver()

    graph = build_research_workflow(
        tools,
        llm_client,
        budget=budget,
        top_k=top_k,
        max_rounds=max_rounds,
        max_tool_calls=max_tool_calls,
        checkpointer=checkpointer,
    )

    config = {
        "configurable": {
            "thread_id": str(uuid4()),
        },
        "recursion_limit": max_rounds + 10,
    }

    state = graph.invoke(
        {"question": question},
        config=config,
    )

    return state
