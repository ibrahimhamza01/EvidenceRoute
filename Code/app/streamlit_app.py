"""EvidenceRoute research interface."""

import streamlit as st

from api_client import APIClient


st.set_page_config(
    page_title="EvidenceRoute",
    page_icon="📑",
    layout="wide",
)

api = APIClient()

TERMINAL = {"completed", "failed", "cancelled"}

# Guardrail refusals (Issue #42; same names as routing.guardrails.GUARDRAIL_RULES). There is
# no answer to verify, and the API returns 409 for them.
REFUSAL_STATUSES = {
    "prompt_injection", "investment_advice", "out_of_corpus", "off_topic", "uncited_answer",
}

STRATEGIES = {
    "auto": "Automatic routing",
    "rag": "Standard RAG",
    "agentic": "Agentic RAG",
    "rlm": "RLM research",
}

st.session_state.setdefault("history", [])
st.session_state.setdefault("active_query", None)
st.session_state.setdefault("jobs", {})
st.session_state.setdefault("evidence", {})

st.title("EvidenceRoute")
st.caption(
    "Grounded financial research over SEC filings, "
    "with inspectable evidence and optional claim verification."
)


@st.cache_data(ttl=60)
def backend_info():
    return api.ready(), api.corpus()


try:
    readiness, corpus = backend_info()
except RuntimeError as exc:
    st.error(str(exc))
    if st.button("Retry connection"):
        st.cache_data.clear()
        st.rerun()
    st.stop()


with st.sidebar:
    st.header("Research settings")

    provider = readiness["provider"]
    st.write(f"Provider: **{provider}**")
    st.write(f"Corpus: **{corpus['mode']}**")

    if provider == "mock":
        st.info("Offline mock mode — no paid model calls.")

    st.divider()
    st.subheader("Example questions")

    examples = [
        "What export control risks did NVIDIA disclose?",
        "Compare NVIDIA and AMD supply chain risks.",
        "What common risks appear across all companies?",
    ]

    for example in examples:
        st.caption(example)

    st.divider()
    st.caption(
        "Session history is not conversational model memory."
    )


cols = st.columns(4)

cols[0].metric("Companies", corpus["companies"])
cols[1].metric("SEC filings", corpus["filings"])
cols[2].metric("Sections", corpus["sections"])
cols[3].metric("Evidence chunks", f"{corpus['chunks']:,}")

st.caption(
    "Fiscal years: "
    + ", ".join(map(str, corpus["fiscal_years"]))
)

st.divider()


def perform_action(query_id, action):
    try:
        job = api.action(query_id, action)
        st.session_state.jobs[query_id] = job
    except RuntimeError as exc:
        st.error(str(exc))


def show_evidence(query_id, citation):
    chunk_id = citation["chunk_id"]

    title = (
        f"{citation['ticker']} | "
        f"FY{citation['fiscal_year']} | "
        f"{citation['section_name']}"
    )

    with st.expander(title):
        if st.button(
            "Inspect original evidence",
            key=f"evidence-{query_id}-{chunk_id}",
        ):
            try:
                st.session_state.evidence[chunk_id] = (
                    api.evidence(chunk_id)
                )
            except RuntimeError as exc:
                st.error(str(exc))

        chunk = st.session_state.evidence.get(chunk_id)

        if chunk:
            st.write("Company:", chunk["company_name"])
            st.write("Document:", chunk["document_id"])
            st.write("Chunk ID:", chunk["chunk_id"])
            st.write("Section:", chunk["section_name"])
            st.text(chunk["text"])
            st.link_button(
                "Open original SEC filing",
                chunk["source_url"],
            )


def show_job(job):
    query_id = job["query_id"]
    status = job["status"]

    with st.chat_message("user"):
        st.write(job["request"]["question"])

    with st.chat_message("assistant"):
        st.caption(f"Query ID: {query_id}")

        if status == "awaiting_confirmation":
            st.warning(
                "This question requires paid RLM research."
            )
            st.json(job["confirmation"])

            left, right = st.columns(2)

            if left.button(
                "Confirm paid execution",
                key=f"confirm-{query_id}",
                type="primary",
            ):
                perform_action(query_id, "confirm")
                st.rerun()

            if right.button(
                "Cancel",
                key=f"cancel-{query_id}",
            ):
                perform_action(query_id, "cancel")
                st.rerun()

        elif status in {"pending", "running"}:
            st.status(
                "Research queued..." if status == "pending"
                else "Researching...",
                state="running",
            )

            if status == "pending":
                if st.button(
                    "Cancel queued research",
                    key=f"pending-cancel-{query_id}",
                ):
                    perform_action(query_id, "cancel")
                    st.rerun()

        elif status == "cancelled":
            st.info("Research cancelled before execution.")

        elif status == "failed":
            st.error(
                job.get("error") or "Research execution failed."
            )

        elif status == "completed":
            response = job.get("response") or {}
            metadata = job.get("metadata") or {}

            st.caption(
                f"Strategy: {response.get('strategy')} | "
                f"Research status: {job['research_status']}"
            )

            if job["research_status"] != "success":
                st.warning(
                    "Research returned an incomplete or "
                    "non-success result. Review its status."
                )

            st.markdown(response.get("answer", ""))

            citations = response.get("citations", [])

            st.subheader(f"Evidence sources ({len(citations)})")

            seen = set()

            for citation in citations:
                chunk_id = citation["chunk_id"]

                if chunk_id not in seen:
                    show_evidence(query_id, citation)
                    seen.add(chunk_id)

            verification = job.get("verification")

            st.subheader("Claim verification")

            if job["research_status"] in REFUSAL_STATUSES:
                st.caption(
                    "Verification is not available for refused questions."
                )

            elif verification is None:
                if provider == "claude":
                    st.caption(
                        "Verification makes additional paid "
                        "model calls subject to a cost cap."
                    )

                if st.button(
                    "Verify answer",
                    key=f"verify-{query_id}",
                ):
                    perform_action(query_id, "verify")
                    st.rerun()

            elif verification["status"] == "completed":
                report = verification["report"]

                st.write(
                    "Overall status:",
                    report.get("overall_status"),
                )

                if provider == "mock":
                    st.caption(
                        "Mock verification checks provenance, "
                        "not factual support."
                    )

                st.json(report.get("counts", {}))

                with st.expander("Claim-level verification report"):
                    st.json(report)

            elif verification["status"] == "failed":
                st.error(verification.get("error"))

            else:
                st.status(
                    "Verification queued..."
                    if verification["status"] == "pending"
                    else "Verifying claims...",
                    state="running",
                )

        with st.expander("Execution inspector"):
            st.json(job.get("metadata", {}))


@st.fragment(run_every=2)
def research_history():
    for query_id in st.session_state.history:
        job = st.session_state.jobs[query_id]

        verification = job.get("verification") or {}

        needs_poll = (
            job["status"] not in TERMINAL
            or verification.get("status")
            in {"pending", "running"}
        )

        if needs_poll:
            try:
                job = api.status(query_id)
                st.session_state.jobs[query_id] = job
            except RuntimeError as exc:
                st.warning(
                    f"Polling failed: {exc}. "
                    "The question will not be resubmitted."
                )

        if (
            query_id == st.session_state.active_query
            and job["status"] in TERMINAL
        ):
            st.session_state.active_query = None
            st.rerun()

        show_job(job)


research_history()

available = readiness.get("strategies", {})

options = ["auto"] + [
    name for name in ["rag", "agentic", "rlm"]
    if available.get(name, False)
]

with st.bottom:
    strategy = st.selectbox(
        "Research strategy",
        options,
        index=0,
        format_func=lambda name: STRATEGIES[name],
        label_visibility="collapsed",
    )

    question = st.chat_input(
        "Ask a question about SEC filings...",
        disabled=st.session_state.active_query is not None,
    )

if question and question.strip():
    try:
        job = api.submit(question.strip(), strategy)
        query_id = job["query_id"]

        st.session_state.jobs[query_id] = job

        if query_id not in st.session_state.history:
            st.session_state.history.append(query_id)

        st.session_state.active_query = query_id
        st.rerun()

    except RuntimeError as exc:
        st.error(str(exc))
