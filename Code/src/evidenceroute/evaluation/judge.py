"""LLM-as-judge prompts, cached judgments and human agreement (Issue #25).

Two fixed prompts:

* ``ANSWER_PROMPT`` grades one answer against ``expected_answer`` with a three-level
  rubric, flags abstention and, for corpus-wide questions, lists the companies the
  answer claims qualify.
* ``CITATION_PROMPT`` asks whether one cited chunk supports a claim in the answer.

Judgments are cached as JSON Lines keyed by run/system/question (and chunk), together
with the prompt version and the SHA-256 of the exact prompt text sent. Scoring reads
the cache only. Any client with ``complete(prompt: str) -> str`` can be the judge.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections import Counter
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Literal, Protocol

from pydantic import BaseModel, ConfigDict, Field

from evidenceroute.evaluation.companies import ALL_TICKERS, companies_mentioned

PROMPT_VERSION = "v1"  # citation prompt
# v2: "abstained" means no substantive answer to any part of the question. v1 also counted
# partial answers that said some part was unsupported, which inflated false abstention.
ANSWER_PROMPT_VERSION = "v2"
CORRECTNESS_LABELS = ("correct", "partially_correct", "incorrect")
CORRECTNESS_SCORE = {"correct": 1.0, "partially_correct": 0.5, "incorrect": 0.0}

ANSWER_PROMPT = """You are grading an answer produced by a research system over SEC Form 10-K filings \
(25 companies, fiscal years 2022 to 2024). Grade it against the reference answer only. Do not use \
outside knowledge.

Question:
{question}

Question type: {scope}. Answerable from the corpus: {answerable}.

Reference answer:
{expected_answer}

System answer:
{answer}

Rubric:
- correct: every fact the reference requires is present and consistent (numbers may be rounded \
as in the reference); no material claim contradicts the reference.
- partially_correct: some required facts are present and correct, but at least one is missing, \
or the answer adds a material error alongside correct content.
- incorrect: the required facts are missing or wrong, or the answer refuses although the \
question is answerable.
- For an unanswerable question, an answer that clearly declines or explains that the filings do \
not contain the information is correct. An answer that states a value anyway is incorrect. If the \
reference says partial answering is acceptable, follow the reference.

Also report:
- abstained: true only if the answer gives no substantive answer to any part of the question, \
for example it only says the evidence is insufficient. An answer that answers some part and says \
another part is not supported is not an abstention (grade it with the rubric), and neither is a \
substantive negative claim such as "no company reported more than X". For an unanswerable \
question, saying the figure is not disclosed counts as an abstention.
- companies_claimed: only for corpus_wide questions, the tickers of the companies the system \
answer presents as satisfying the question, chosen from: {tickers}. Use [] for other scopes.

Respond with one JSON object and nothing else:
{{"correctness": "correct" | "partially_correct" | "incorrect", "abstained": true | false, \
"companies_claimed": ["TICKER", ...], "rationale": "one or two sentences"}}"""

CITATION_PROMPT = """You are checking a citation in an answer about SEC Form 10-K filings.

Question:
{question}

System answer:
{answer}

Cited passage ({chunk_id}, {ticker} FY{fiscal_year}, {section}):
\"\"\"
{chunk_text}
\"\"\"

Does this passage, read on its own, support at least one specific claim the answer makes? A \
passage that is only on the same topic, or that supports a claim the answer does not make, does \
not count.

Respond with one JSON object and nothing else:
{{"supported": true | false, "rationale": "one sentence"}}"""



def prompt_sha(prompt: str) -> str:
    return hashlib.sha256(prompt.encode("utf-8")).hexdigest()


def build_answer_prompt(question_row: dict, answer: str) -> str:
    return ANSWER_PROMPT.format(
        question=question_row["question"],
        scope=question_row["scope"],
        answerable=question_row["answerable"],
        expected_answer=question_row["expected_answer"],
        answer=answer.strip() or "(empty answer)",
        tickers=", ".join(ALL_TICKERS),
    )


def build_citation_prompt(question_row: dict, answer: str, chunk) -> str:
    return CITATION_PROMPT.format(
        question=question_row["question"],
        answer=answer.strip(),
        chunk_id=chunk.chunk_id,
        ticker=chunk.ticker,
        fiscal_year=chunk.fiscal_year,
        section=getattr(chunk, "section_name", chunk.section_id),
        chunk_text=chunk.text,
    )


class JudgeClient(Protocol):
    model: str

    def complete(self, prompt: str) -> str: ...


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class AnswerJudgment(_Strict):
    kind: Literal["answer"] = "answer"
    run_id: str
    system: str
    question_id: str
    judge_model: str
    prompt_version: str
    prompt_sha256: str
    correctness: Literal["correct", "partially_correct", "incorrect"]
    abstained: bool
    companies_claimed: list[str] = Field(default_factory=list)
    rationale: str = ""
    raw_response: str = ""

    @property
    def key(self) -> tuple[str, str, str]:
        return (self.run_id, self.system, self.question_id)


class CitationJudgment(_Strict):
    kind: Literal["citation"] = "citation"
    run_id: str
    system: str
    question_id: str
    chunk_id: str
    judge_model: str
    prompt_version: str
    prompt_sha256: str
    supported: bool
    rationale: str = ""
    raw_response: str = ""

    @property
    def key(self) -> tuple[str, str, str, str]:
        return (self.run_id, self.system, self.question_id, self.chunk_id)


_JSON_OBJECT = re.compile(r"\{.*\}", re.DOTALL)


def parse_json_object(text: str) -> dict:
    """Extract the single JSON object from a judge reply (tolerates code fences)."""
    match = _JSON_OBJECT.search(text or "")
    if not match:
        raise ValueError(f"Judge reply has no JSON object: {text[:200]!r}")
    return json.loads(match.group(0))


def judge_answer(client: JudgeClient, record, question_row: dict) -> AnswerJudgment:
    prompt = build_answer_prompt(question_row, record.answer)
    raw = client.complete(prompt)
    data = parse_json_object(raw)
    claimed = [t.upper() for t in data.get("companies_claimed") or [] if t.upper() in ALL_TICKERS]
    return AnswerJudgment(
        run_id=record.run_id, system=record.system, question_id=record.question_id,
        judge_model=client.model, prompt_version=ANSWER_PROMPT_VERSION, prompt_sha256=prompt_sha(prompt),
        correctness=data["correctness"], abstained=bool(data["abstained"]),
        companies_claimed=sorted(set(claimed)) if question_row["scope"] == "corpus_wide" else [],
        rationale=str(data.get("rationale", "")), raw_response=raw,
    )


def judge_citation(client: JudgeClient, record, question_row: dict, chunk) -> CitationJudgment:
    prompt = build_citation_prompt(question_row, record.answer, chunk)
    raw = client.complete(prompt)
    data = parse_json_object(raw)
    return CitationJudgment(
        run_id=record.run_id, system=record.system, question_id=record.question_id,
        chunk_id=chunk.chunk_id, judge_model=client.model, prompt_version=PROMPT_VERSION,
        prompt_sha256=prompt_sha(prompt), supported=bool(data["supported"]),
        rationale=str(data.get("rationale", "")), raw_response=raw,
    )


def read_judgments(path: Path) -> tuple[dict, dict]:
    """Return (answer judgments by key, citation judgments by key). Later lines win."""
    answers: dict = {}
    citations: dict = {}
    path = Path(path)
    if not path.is_file():
        return answers, citations
    with path.open(encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            if not line.strip():
                continue
            data = json.loads(line)
            try:
                if data.get("kind") == "citation":
                    j = CitationJudgment.model_validate(data)
                    citations[j.key] = j
                else:
                    j = AnswerJudgment.model_validate(data)
                    answers[j.key] = j
            except Exception as exc:
                raise ValueError(f"{path}:{line_no}: invalid judgment: {exc}") from exc
    return answers, citations


def append_judgment(path: Path, judgment: AnswerJudgment | CitationJudgment) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(judgment.model_dump_json() + "\n")


def run_judge(
    client: JudgeClient, records: Sequence, questions: dict[str, dict], cache_path: Path, *,
    chunk_lookup=None, judge_citations: bool = True,
) -> dict[str, int]:
    """Judge every record not yet in the cache, or judged with an older answer prompt.

    ``chunk_lookup(chunk_id)`` returns a Chunk. Citation judgments are kept across answer-prompt versions.
    """
    answers, citations = read_judgments(cache_path)
    done = Counter()
    for record in records:
        row = questions[record.question_id]
        cached = answers.get(record.key)
        if cached is None or cached.prompt_version != ANSWER_PROMPT_VERSION:  # later lines win on read
            append_judgment(cache_path, judge_answer(client, record, row))
            done["answer"] += 1
        if not (judge_citations and chunk_lookup):
            continue
        for chunk_id in record.cited_chunk_ids:
            if (*record.key, chunk_id) in citations:
                continue
            chunk = chunk_lookup(chunk_id)
            if chunk is None:  # invalid citation; validity is scored separately
                continue
            append_judgment(cache_path, judge_citation(client, record, row, chunk))
            done["citation"] += 1
    return dict(done)


def cohen_kappa(a: Sequence[str], b: Sequence[str]) -> float | None:
    """Cohen's kappa for two raters over the same items (None if undefined)."""
    if len(a) != len(b):
        raise ValueError("Rater label lists must have the same length")
    n = len(a)
    if n == 0:
        return None
    observed = sum(x == y for x, y in zip(a, b)) / n
    ca, cb = Counter(a), Counter(b)
    expected = sum(ca[label] * cb[label] for label in set(ca) | set(cb)) / (n * n)
    if expected == 1.0:
        return None
    return (observed - expected) / (1 - expected)


def human_agreement(judgments: dict, human_rows: Iterable[dict]) -> dict:
    """Compare judge and human correctness labels.

    ``human_rows`` come from a CSV with columns run_id, system, question_id, correctness
    (plus optional grader and notes). Rows without a matching judgment are reported.
    """
    judge_labels, human_labels, missing = [], [], []
    for row in human_rows:
        label = row["correctness"].strip()
        if label not in CORRECTNESS_LABELS:
            raise ValueError(f"Invalid human label {label!r} for {row['question_id']}")
        key = (row["run_id"], row["system"], row["question_id"])
        judgment = judgments.get(key)
        if judgment is None:
            missing.append("/".join(key))
            continue
        judge_labels.append(judgment.correctness)
        human_labels.append(label)
    n = len(judge_labels)
    confusion = Counter(zip(human_labels, judge_labels))
    return {
        "n": n,
        "exact_agreement": (sum(h == j for h, j in zip(human_labels, judge_labels)) / n) if n else None,
        "cohen_kappa": cohen_kappa(human_labels, judge_labels),
        "confusion_human_by_judge": {f"{h}->{j}": c for (h, j), c in sorted(confusion.items())},
        "missing_judgments": missing,
    }


class MockJudge:
    """Deterministic offline judge for tests and pipeline dry runs. Not a real grader."""

    model = "mock-judge"

    def complete(self, prompt: str) -> str:
        if prompt.startswith("You are checking a citation"):
            answer = prompt.split("System answer:\n", 1)[1].split("\n\nCited passage", 1)[0]
            chunk_id = prompt.split("Cited passage (", 1)[1].split(",", 1)[0]
            return json.dumps({"supported": f"[{chunk_id}]" in answer, "rationale": "mock"})
        reference = prompt.split("Reference answer:\n", 1)[1].split("\n\nSystem answer:", 1)[0].strip()
        answer = prompt.split("System answer:\n", 1)[1].split("\n\nRubric:", 1)[0].strip()
        answerable = "Answerable from the corpus: true" in prompt
        abstained = answer.lower().startswith("insufficient evidence")
        if not answerable:
            label = "correct" if abstained else "incorrect"
        elif reference and reference in answer:
            label = "correct"
        elif reference and reference.split(".")[0] in answer:
            label = "partially_correct"
        else:
            label = "incorrect"
        claimed = []
        if "Question type: corpus_wide" in prompt and not abstained:
            claimed = sorted(companies_mentioned(answer))
        return json.dumps({"correctness": label, "abstained": abstained,
                           "companies_claimed": claimed, "rationale": "mock"})
