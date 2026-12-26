"""Stage-5 eval harness + ablation scoring (#40).

Public seams:

- :func:`recall_at_k` — retrieval hit against golden citations
- :func:`score_refusal` — automated structured-refusal metric
- :func:`load_golden_set` — load/normalize ``evals/golden_set.json``
- :func:`load_gpc_unit_tests` — load/normalize ``evals/gpc_unit_tests_*.json``
- :func:`retrieve_for_step` — Stage 3 ablation step → parents
- :func:`judge_citation_faithfulness` / :func:`judge_groundedness` — LLM-as-judge
- :func:`judge_answer_correctness` — LLM-as-judge vs golden ``expected_answer``
- :func:`run_ablation_curve` — vector → hybrid → hybrid+rerank metrics
- :func:`sample_for_sme_review` — deterministic stratified SME spot-check sampler
- :func:`render_sme_worksheet_markdown` — Markdown calibration sheet for SMEs
- :class:`ItemEvalResult` / ``on_item`` — per-item progress callback
- :class:`EvalTracer` / :class:`NullTracer` / :class:`LangfuseTracer` — curve traces
"""
from __future__ import annotations

import json
import random
import re
from collections import defaultdict
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, Protocol, Sequence

from instructamate.stage3_retrieve import (
    DEFAULT_N,
    DEFAULT_P,
    ParentHit,
    ParentReranker,
    QueryEmbedder,
    retrieve_parents,
)
from instructamate.stage4_qa import (
    CANONICAL_REFUSAL,
    Citation,
    Completer,
    QaResult,
    answer_from_parents,
    page_from_token,
)

__all__ = [
    "ABLATION_STEPS",
    "AblationPoint",
    "AblationStep",
    "CompleterJudge",
    "CorrectnessVerdict",
    "DEFAULT_GOLDEN_SET",
    "EvalItem",
    "EvalTracer",
    "ItemEvalResult",
    "Judge",
    "JudgeVerdict",
    "LangfuseTracer",
    "NullTracer",
    "format_eval_question",
    "judge_answer_correctness",
    "judge_citation_faithfulness",
    "judge_groundedness",
    "load_golden_set",
    "load_gpc_unit_tests",
    "recall_at_k",
    "render_sme_worksheet_markdown",
    "retrieve_for_step",
    "run_ablation_curve",
    "sample_for_sme_review",
    "score_refusal",
]

DEFAULT_GOLDEN_SET = (
    Path(__file__).resolve().parents[2] / "evals" / "golden_set.json"
)

AblationStep = Literal["vector", "hybrid", "hybrid_rerank"]
ABLATION_STEPS: tuple[AblationStep, ...] = ("vector", "hybrid", "hybrid_rerank")

_FAITHFULNESS_SYSTEM = """\
You are judging citation faithfulness for InstructaMate answers.

citation faithfulness: every cited (source, unit, page) must support the answer;
the answer must not rely on uncited claims from the evidence.

Respond with a single JSON object and nothing else:
{"faithful": <bool>, "grounded": <bool>, "rationale": "<short reason>"}
Set grounded to true when the answer is supportable by the evidence overall.
"""

_GROUNDEDNESS_SYSTEM = """\
You are judging groundedness for InstructaMate answers.

groundedness: every factual claim in the answer must be supported by the
provided parent chunks. Flag invented numbers, type-specific facts, or
claims absent from the evidence.

Respond with a single JSON object and nothing else:
{"faithful": <bool>, "grounded": <bool>, "rationale": "<short reason>"}
Set faithful to true when cited locations (if any) match the evidence pages.
"""

_CORRECTNESS_SYSTEM = """\
You are judging answer correctness for InstructaMate against a gold answer.

correctness: the candidate answer must convey the same essential facts as the
expected answer for this question. Paraphrase is fine; missing a required fact,
contradicting the gold, or refusing when gold answers is incorrect.

Respond with a single JSON object and nothing else:
{"correct": <bool>, "rationale": "<short reason>"}
"""


@dataclass(frozen=True)
class EvalItem:
    """One golden-set or GPC unit-test item with normalized citation units."""

    id: str
    question: str
    expected_behavior: str
    expected_answer: str
    citations: tuple[Citation, ...]
    category: str
    content_type: str
    difficulty: str
    verified_absent_terms: tuple[str, ...]
    choices: tuple[str, ...] = ()


def format_eval_question(item: EvalItem) -> str:
    """Format an eval item's question for Q&A / judging, appending MCQ choices if present."""
    if not item.choices:
        return item.question
    options = "\n".join(f"- {choice}" for choice in item.choices)
    return f"{item.question}\n\nChoices:\n{options}"


@dataclass(frozen=True)
class JudgeVerdict:
    """Structured LLM-as-judge outcome for faithfulness / groundedness."""

    faithful: bool
    grounded: bool
    rationale: str


@dataclass(frozen=True)
class CorrectnessVerdict:
    """Structured LLM-as-judge outcome vs golden ``expected_answer``."""

    correct: bool
    rationale: str


@dataclass(frozen=True)
class AblationPoint:
    """Aggregated metrics for one Stage 3 ablation step."""

    step: AblationStep
    recall_at_k: float
    refusal_accuracy: float | None
    faithfulness: float | None
    groundedness: float | None
    correctness: float | None


@dataclass(frozen=True)
class ItemEvalResult:
    """One item's scores under one ablation step (for progress callbacks)."""

    step: AblationStep
    index: int
    total: int
    item: EvalItem
    result: QaResult | None
    recall: float | None
    refusal_ok: bool | None
    faithful: bool | None
    grounded: bool | None
    correct: bool | None
    faithfulness_rationale: str | None = None
    groundedness_rationale: str | None = None
    correctness_rationale: str | None = None


class Judge(Protocol):
    """Thin port over an LLM (or a fake) for eval judging."""

    def judge(self, system: str, user: str) -> str:
        """Return judge completion text."""


class EvalTracer(Protocol):
    """Port for ablation-curve traces (Langfuse or a no-op)."""

    def start_run(self, name: str, metadata: dict[str, Any]) -> Any:
        """Begin a curve run; return an opaque run handle if useful."""

    def trace_item(self, *, step: AblationStep, item_id: str, **payload: Any) -> None:
        """Record one item evaluation under the current run."""

    def end_run(self) -> None:
        """Flush / close the current run."""


class NullTracer:
    """No-op tracer for offline unit tests."""

    def start_run(self, name: str, metadata: dict[str, Any]) -> None:
        del name, metadata
        return None

    def trace_item(self, *, step: AblationStep, item_id: str, **payload: Any) -> None:
        del step, item_id, payload

    def end_run(self) -> None:
        return None


class LangfuseTracer:
    """Thin Langfuse adapter for ablation-curve traces.

    Reads ``LANGFUSE_PUBLIC_KEY`` / ``LANGFUSE_SECRET_KEY`` (and optional
    ``LANGFUSE_BASE_URL``) via the Langfuse SDK defaults when ``client`` is
    omitted. Requires the optional ``langfuse`` extra.
    """

    def __init__(self, client: Any | None = None) -> None:
        if client is None:
            from langfuse import Langfuse

            client = Langfuse()
        self._client = client
        self._root: Any | None = None
        self._root_cm: Any | None = None

    def start_run(self, name: str, metadata: dict[str, Any]) -> Any:
        self._root_cm = self._client.start_as_current_observation(
            name=name,
            as_type="span",
            metadata=metadata,
        )
        self._root = self._root_cm.__enter__()
        return self._root

    def trace_item(self, *, step: AblationStep, item_id: str, **payload: Any) -> None:
        if self._root is None:
            return
        with self._root.start_as_current_observation(
            name=f"{step}:{item_id}",
            as_type="evaluator",
            input={"step": step, "item_id": item_id},
            output=payload,
            metadata={"step": step, "item_id": item_id},
        ) as obs:
            for key in ("recall", "refusal_ok", "faithful", "grounded", "correct"):
                if key in payload and payload[key] is not None:
                    value = payload[key]
                    if isinstance(value, bool):
                        value = 1.0 if value else 0.0
                    obs.score(name=key, value=float(value), data_type="NUMERIC")

    def end_run(self) -> None:
        if self._root_cm is not None:
            self._root_cm.__exit__(None, None, None)
            self._root_cm = None
            self._root = None
        flush = getattr(self._client, "flush", None)
        if callable(flush):
            flush()


class CompleterJudge:
    """Adapt a :class:`~instructamate.stage4_qa.Completer` to :class:`Judge`."""

    def __init__(self, completer: Completer) -> None:
        self._completer = completer

    def judge(self, system: str, user: str) -> str:
        return self._completer.complete(system, user)


def recall_at_k(
    retrieved: Sequence[ParentHit],
    gold_citations: Sequence[Citation],
    *,
    k: int | None = None,
) -> float:
    """Return 1.0 if any gold citation key appears in the top-``k`` parents.

    Citation identity is ``(source, unit, page)``. Empty gold yields 0.0.
    """
    if not gold_citations:
        return 0.0
    top = list(retrieved) if k is None else list(retrieved)[:k]
    allowed = _citation_keys_from_parents(top)
    gold_keys = {(c.source, c.unit, c.page) for c in gold_citations}
    return 1.0 if gold_keys & allowed else 0.0


def score_refusal(result: QaResult, expected_behavior: str) -> bool:
    """Return whether ``result`` matches the expected refuse-or-cite behaviour.

    ``refuse`` requires the structured refusal signal (``grounded`` false +
    canonical string). ``answer`` requires a grounded result.
    """
    is_refusal = (
        result.grounded is False
        and result.answer == CANONICAL_REFUSAL
        and result.citations == ()
    )
    if expected_behavior == "refuse":
        return is_refusal
    if expected_behavior == "answer":
        return result.grounded is True and not is_refusal
    return False


def load_golden_set(path: Path | None = None) -> list[EvalItem]:
    """Load golden-set items, normalizing citation ``unit`` to ``str``."""
    target = DEFAULT_GOLDEN_SET if path is None else Path(path)
    payload = json.loads(target.read_text(encoding="utf-8"))
    raw_items = payload.get("items")
    if not isinstance(raw_items, list):
        raise ValueError(f"golden set missing items list: {target}")
    return [_parse_eval_item(item) for item in raw_items]


_GPC_FILE_KEY = re.compile(r"gpc_unit_tests_unit(\d+)([a-zA-Z]*)\.json$")


def _gpc_file_sort_key(path: Path) -> tuple[int, int, str, str]:
    match = _GPC_FILE_KEY.match(path.name)
    if match is not None:
        return (0, int(match.group(1)), match.group(2).lower(), path.name)
    return (1, 0, "", path.name)


def load_gpc_unit_tests(evals_dir: Path | str | None = None) -> list[EvalItem]:
    """Load all ``gpc_unit_tests_*.json`` fixtures in deterministic natural unit order.

    Defaults to the directory containing :data:`DEFAULT_GOLDEN_SET`. Normalizes
    items into :class:`EvalItem` using the same citation normalization logic as
    :func:`load_golden_set` and preserves multiple-choice ``choices``.
    """
    directory = DEFAULT_GOLDEN_SET.parent if evals_dir is None else Path(evals_dir)
    if not directory.is_dir():
        raise FileNotFoundError(f"evals directory not found: {directory}")
    files = sorted(directory.glob("gpc_unit_tests_*.json"), key=_gpc_file_sort_key)
    items: list[EvalItem] = []
    for file_path in files:
        payload = json.loads(file_path.read_text(encoding="utf-8"))
        raw_items = payload.get("items")
        if not isinstance(raw_items, list):
            raise ValueError(f"GPC unit test file missing items list: {file_path}")
        items.extend(_parse_eval_item(item) for item in raw_items)
    return items


def retrieve_for_step(
    step: AblationStep,
    query: str,
    collection: Any,
    embedder: QueryEmbedder,
    *,
    reranker: ParentReranker | None = None,
    n: int = DEFAULT_N,
    p: int = DEFAULT_P,
    sources: Sequence[str] | None = None,
) -> list[ParentHit]:
    """Retrieve parents for one Stage 3 ablation step.

    ``vector`` → fusion vector, no rerank.
    ``hybrid`` → ``$rankFusion``, no rerank.
    ``hybrid_rerank`` → hybrid + required ``reranker``.
    ``sources`` is forwarded to :func:`retrieve_parents` (``None`` = whole corpus).
    """
    if step == "vector":
        fusion: Literal["vector", "hybrid"] = "vector"
        active_reranker: ParentReranker | None = None
    elif step == "hybrid":
        fusion = "hybrid"
        active_reranker = None
    elif step == "hybrid_rerank":
        if reranker is None:
            raise ValueError("hybrid_rerank step requires a reranker")
        fusion = "hybrid"
        active_reranker = reranker
    else:
        raise ValueError(f"unknown ablation step: {step!r}")

    return retrieve_parents(
        query,
        collection,
        embedder,
        n=n,
        p=p,
        fusion=fusion,
        reranker=active_reranker,
        sources=sources,
    )


def judge_citation_faithfulness(
    question: str,
    answer: str,
    citations: Sequence[Citation],
    evidence: Sequence[ParentHit],
    judge: Judge,
) -> JudgeVerdict:
    """LLM-as-judge: do citations faithfully support the answer?"""
    user = _judge_user_prompt(question, answer, citations, evidence)
    return _parse_verdict(judge.judge(_FAITHFULNESS_SYSTEM, user))


def judge_groundedness(
    question: str,
    answer: str,
    parents: Sequence[ParentHit],
    judge: Judge,
) -> JudgeVerdict:
    """LLM-as-judge: is every claim in the answer grounded in parents?"""
    user = _judge_user_prompt(question, answer, (), parents)
    return _parse_verdict(judge.judge(_GROUNDEDNESS_SYSTEM, user))


def judge_answer_correctness(
    question: str,
    answer: str,
    expected_answer: str,
    judge: Judge,
) -> CorrectnessVerdict:
    """LLM-as-judge: does ``answer`` match gold ``expected_answer`` in substance?"""
    user = (
        f"Question:\n{question}\n\n"
        f"Expected answer:\n{expected_answer}\n\n"
        f"Candidate answer:\n{answer}"
    )
    return _parse_correctness_verdict(judge.judge(_CORRECTNESS_SYSTEM, user))


def run_ablation_curve(
    items: Sequence[EvalItem],
    collection: Any,
    embedder: QueryEmbedder,
    *,
    completer: Completer | None = None,
    judge: Judge | None = None,
    reranker: ParentReranker | None = None,
    k: int = DEFAULT_P,
    n: int = DEFAULT_N,
    p: int = DEFAULT_P,
    sources: Sequence[str] | None = None,
    tracer: EvalTracer | None = None,
    on_item: Callable[[ItemEvalResult], None] | None = None,
) -> list[AblationPoint]:
    """Score the three Stage 3 ablation steps on ``items``.

    ``recall_at_k`` averages over items with non-empty gold citations.
    ``refusal_accuracy`` averages over all items when ``completer`` is set.
    Faithfulness / groundedness / correctness average over grounded answers
    when ``judge`` is set. ``sources`` is forwarded to :func:`retrieve_for_step`
    (``None`` = whole corpus). ``on_item`` receives each item as it finishes.
    Traces land on ``tracer`` when provided.
    """
    active = tracer if tracer is not None else NullTracer()
    active.start_run(
        "ablation_curve",
        {
            "k": k,
            "n": n,
            "p": p,
            "items": len(items),
            "sources": list(sources) if sources is not None else None,
        },
    )
    try:
        return [
            _score_step(
                step,
                items,
                collection,
                embedder,
                completer=completer,
                judge=judge,
                reranker=reranker,
                k=k,
                n=n,
                p=p,
                sources=sources,
                tracer=active,
                on_item=on_item,
            )
            for step in ABLATION_STEPS
        ]
    finally:
        active.end_run()


def _score_step(
    step: AblationStep,
    items: Sequence[EvalItem],
    collection: Any,
    embedder: QueryEmbedder,
    *,
    completer: Completer | None,
    judge: Judge | None,
    reranker: ParentReranker | None,
    k: int,
    n: int,
    p: int,
    sources: Sequence[str] | None,
    tracer: EvalTracer,
    on_item: Callable[[ItemEvalResult], None] | None,
) -> AblationPoint:
    recalls: list[float] = []
    refusal_hits: list[float] = []
    faithful_hits: list[float] = []
    grounded_hits: list[float] = []
    correct_hits: list[float] = []
    total = len(items)

    for index, item in enumerate(items, start=1):
        parents = retrieve_for_step(
            step,
            item.question,
            collection,
            embedder,
            reranker=reranker,
            n=n,
            p=p,
            sources=sources,
        )
        recall: float | None = None
        if item.citations:
            recall = recall_at_k(parents, item.citations, k=k)
            recalls.append(recall)

        qa_question = format_eval_question(item)
        refusal_ok: bool | None = None
        result: QaResult | None = None
        if completer is not None:
            result = answer_from_parents(qa_question, parents, completer)
            refusal_ok = score_refusal(result, item.expected_behavior)
            refusal_hits.append(1.0 if refusal_ok else 0.0)

        faithful: bool | None = None
        grounded: bool | None = None
        correct: bool | None = None
        faith_rationale: str | None = None
        ground_rationale: str | None = None
        correct_rationale: str | None = None
        if (
            judge is not None
            and result is not None
            and result.grounded
            and item.expected_behavior == "answer"
        ):
            faith_verdict = judge_citation_faithfulness(
                qa_question,
                result.answer,
                result.citations,
                parents,
                judge,
            )
            ground_verdict = judge_groundedness(
                qa_question,
                result.answer,
                parents,
                judge,
            )
            correct_verdict = judge_answer_correctness(
                qa_question,
                result.answer,
                item.expected_answer,
                judge,
            )
            faithful = faith_verdict.faithful
            grounded = ground_verdict.grounded
            correct = correct_verdict.correct
            faith_rationale = faith_verdict.rationale
            ground_rationale = ground_verdict.rationale
            correct_rationale = correct_verdict.rationale
            faithful_hits.append(1.0 if faithful else 0.0)
            grounded_hits.append(1.0 if grounded else 0.0)
            correct_hits.append(1.0 if correct else 0.0)

        tracer.trace_item(
            step=step,
            item_id=item.id,
            recall=recall,
            refusal_ok=refusal_ok,
            faithful=faithful,
            grounded=grounded,
            correct=correct,
        )
        if on_item is not None:
            on_item(
                ItemEvalResult(
                    step=step,
                    index=index,
                    total=total,
                    item=item,
                    result=result,
                    recall=recall,
                    refusal_ok=refusal_ok,
                    faithful=faithful,
                    grounded=grounded,
                    correct=correct,
                    faithfulness_rationale=faith_rationale,
                    groundedness_rationale=ground_rationale,
                    correctness_rationale=correct_rationale,
                )
            )

    return AblationPoint(
        step=step,
        recall_at_k=_mean(recalls),
        refusal_accuracy=_mean_or_none(refusal_hits, enabled=completer is not None),
        faithfulness=_mean_or_none(faithful_hits, enabled=judge is not None),
        groundedness=_mean_or_none(grounded_hits, enabled=judge is not None),
        correctness=_mean_or_none(correct_hits, enabled=judge is not None),
    )


def sample_for_sme_review(
    rows: Sequence[ItemEvalResult],
    *,
    fraction: float = 0.2,
    seed: int = 42,
    step: AblationStep | None = "hybrid_rerank",
) -> list[ItemEvalResult]:
    """Deterministically sample evaluated items for SME judge calibration.

    Filters ``rows`` to ``step`` when specified (or uses all rows when
    ``step is None``). Selects ``max(1, round(len(pool) * fraction))`` items
    (capped at ``len(pool)``, or ``[]`` when the pool is empty), prioritizing
    items where any automated or judge metric failed up to half the budget,
    then filling remaining slots stratified across ``(category, expected_behavior)``.
    """
    if not (0.0 < fraction <= 1.0):
        raise ValueError(f"fraction must be in (0.0, 1.0], got {fraction!r}")

    pool = [row for row in rows if step is None or row.step == step]
    if not pool:
        return []

    budget = min(len(pool), max(1, round(len(pool) * fraction)))
    rng = random.Random(seed)

    indexed_pool = list(enumerate(pool))
    failures = [pair for pair in indexed_pool if _has_eval_failure(pair[1])]
    passing = [pair for pair in indexed_pool if not _has_eval_failure(pair[1])]

    failure_cap = 1 if budget == 1 else budget // 2
    selected_failures = _stratified_pick(failures, min(len(failures), failure_cap), rng)
    chosen_indices = {idx for idx, _ in selected_failures}

    remaining = budget - len(selected_failures)
    selected_passing = _stratified_pick(passing, min(len(passing), remaining), rng)
    chosen_indices.update(idx for idx, _ in selected_passing)

    still_needed = budget - len(chosen_indices)
    if still_needed > 0:
        leftover_failures = [pair for pair in failures if pair[0] not in chosen_indices]
        extra = _stratified_pick(leftover_failures, still_needed, rng)
        chosen_indices.update(idx for idx, _ in extra)

    selected = [pool[idx] for idx in sorted(chosen_indices)]
    selected.sort(key=lambda r: (not _has_eval_failure(r), r.step, r.index, r.item.id))
    return selected


def render_sme_worksheet_markdown(rows: Sequence[ItemEvalResult]) -> str:
    """Render a Markdown calibration worksheet for club SME spot-checking."""
    lines: list[str] = ["# SME Calibration Worksheet", ""]
    if not rows:
        lines.append("_No items sampled for review._")
        return "\n".join(lines) + "\n"

    failed_count = sum(1 for row in rows if _has_eval_failure(row))
    passing_count = len(rows) - failed_count
    lines.append(
        f"- **Sampled items:** {len(rows)} "
        f"({failed_count} with automated/judge failures, {passing_count} passing)"
    )
    lines.append("")

    for position, row in enumerate(rows, start=1):
        gold_cites = _format_citations(row.item.citations)
        if row.result is None:
            candidate_answer = "(no Q&A)"
            cited_locations = "(none)"
        else:
            candidate_answer = row.result.answer.strip() or "(empty)"
            cited_locations = _format_citations(row.result.citations)

        verdicts = ", ".join(
            [
                f"recall={_format_verdict(row.recall)}",
                f"refusal_ok={_format_verdict(row.refusal_ok)}",
                f"faithful={_format_verdict(row.faithful)}",
                f"grounded={_format_verdict(row.grounded)}",
                f"correct={_format_verdict(row.correct)}",
            ]
        )

        lines.extend(
            [
                f"## {position}. `{row.item.id}` (`{row.step}`)",
                "",
                (
                    f"- **Category:** `{row.item.category}` | "
                    f"**Expected behavior:** `{row.item.expected_behavior}` | "
                    f"**Difficulty:** `{row.item.difficulty}`"
                ),
                f"- **Question:** {_indent_multiline(row.item.question)}",
            ]
        )
        if row.item.choices:
            choices_str = "; ".join(row.item.choices)
            lines.append(f"- **Choices:** {_indent_multiline(choices_str)}")
        lines.extend(
            [
                f"- **Expected answer:** {_indent_multiline(row.item.expected_answer or '(none)')}",
                f"- **Gold citations:** {gold_cites}",
                f"- **Candidate answer:** {_indent_multiline(candidate_answer)}",
                f"- **Cited locations:** {cited_locations}",
                f"- **Verdicts:** {verdicts}",
            ]
        )
        rationale_lines = _format_judge_rationales(row)
        if rationale_lines:
            lines.append("- **Judge rationales:**")
            lines.extend(rationale_lines)
        lines.extend(
            [
                "",
                "- [ ] Agree with judge",
                "- [ ] Disagree — note:",
                "- **SME correctness rating:** [ ] Correct  [ ] Partial  [ ] Incorrect",
                "",
            ]
        )

    return "\n".join(lines).rstrip() + "\n"


def _indent_multiline(text: str) -> str:
    return "\n  ".join(text.splitlines()) if "\n" in text else text


def _format_judge_rationales(row: ItemEvalResult) -> list[str]:
    entries: list[str] = []
    for label, text in (
        ("faithfulness", row.faithfulness_rationale),
        ("groundedness", row.groundedness_rationale),
        ("correctness", row.correctness_rationale),
    ):
        if text:
            entries.append(f"  - *{label}:* {_indent_multiline(text)}")
    return entries


def _has_eval_failure(row: ItemEvalResult) -> bool:
    return (
        (row.recall is not None and row.recall == 0.0)
        or row.refusal_ok is False
        or row.faithful is False
        or row.grounded is False
        or row.correct is False
    )


def _stratified_pick(
    candidates: Sequence[tuple[int, ItemEvalResult]],
    count: int,
    rng: random.Random,
) -> list[tuple[int, ItemEvalResult]]:
    if count <= 0 or not candidates:
        return []
    if count >= len(candidates):
        return list(candidates)

    buckets: dict[tuple[str, str], list[tuple[int, ItemEvalResult]]] = defaultdict(list)
    for pair in candidates:
        item = pair[1].item
        buckets[(item.category, item.expected_behavior)].append(pair)

    strata_keys = sorted(buckets.keys())
    rng.shuffle(strata_keys)
    for key in strata_keys:
        rng.shuffle(buckets[key])

    picked: list[tuple[int, ItemEvalResult]] = []
    while len(picked) < count:
        progressed = False
        for key in strata_keys:
            bucket = buckets[key]
            if not bucket:
                continue
            picked.append(bucket.pop())
            progressed = True
            if len(picked) == count:
                break
        if not progressed:
            break
    return picked


def _format_citations(citations: Sequence[Citation]) -> str:
    if not citations:
        return "(none)"
    return ", ".join(f"`{c.source}:{c.unit}:p{c.page}`" for c in citations)


def _format_verdict(value: bool | float | None) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, bool):
        return "PASS" if value else "FAIL"
    return f"{value:.2f}"


def _mean(values: Sequence[float]) -> float:
    if not values:
        return 0.0
    return sum(values) / len(values)


def _mean_or_none(values: Sequence[float], *, enabled: bool) -> float | None:
    if not enabled or not values:
        return None
    return _mean(values)


def _judge_user_prompt(
    question: str,
    answer: str,
    citations: Sequence[Citation],
    evidence: Sequence[ParentHit],
) -> str:
    cite_lines = [
        f"- {c.source} unit={c.unit} page={c.page}" for c in citations
    ] or ["(none)"]
    evidence_blocks = [_format_parent(i, p) for i, p in enumerate(evidence, start=1)]
    evidence_text = "\n\n".join(evidence_blocks) if evidence_blocks else "(none)"
    return (
        f"Question:\n{question}\n\n"
        f"Answer:\n{answer}\n\n"
        f"Citations:\n" + "\n".join(cite_lines) + "\n\n"
        f"Evidence parents:\n{evidence_text}"
    )


def _format_parent(index: int, parent: ParentHit) -> str:
    pages = ", ".join(parent.pages) if parent.pages else "(none)"
    return (
        f"[{index}] source={parent.source} unit={parent.unit} pages=[{pages}]\n"
        f"{parent.text}"
    )


def _parse_verdict(raw: str) -> JudgeVerdict:
    data = _parse_json_object(raw)
    if data is None:
        return JudgeVerdict(faithful=False, grounded=False, rationale="unparseable judge output")
    faithful = data.get("faithful")
    grounded = data.get("grounded")
    rationale = data.get("rationale")
    if not isinstance(faithful, bool) or not isinstance(grounded, bool):
        return JudgeVerdict(faithful=False, grounded=False, rationale="invalid judge booleans")
    if not isinstance(rationale, str):
        rationale = ""
    return JudgeVerdict(faithful=faithful, grounded=grounded, rationale=rationale.strip())


def _parse_correctness_verdict(raw: str) -> CorrectnessVerdict:
    data = _parse_json_object(raw)
    if data is None:
        return CorrectnessVerdict(correct=False, rationale="unparseable judge output")
    correct = data.get("correct")
    rationale = data.get("rationale")
    if not isinstance(correct, bool):
        return CorrectnessVerdict(correct=False, rationale="invalid judge boolean")
    if not isinstance(rationale, str):
        rationale = ""
    return CorrectnessVerdict(correct=correct, rationale=rationale.strip())


def _parse_json_object(raw: str) -> dict[str, Any] | None:
    text = raw.strip()
    if text.startswith("```"):
        lines = text.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        text = "\n".join(lines).strip()
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        return None
    return data if isinstance(data, dict) else None


_VALID_EXPECTED_BEHAVIORS = frozenset({"answer", "refuse"})


def _parse_eval_item(raw: Any) -> EvalItem:
    if not isinstance(raw, dict):
        raise ValueError("eval item must be an object")
    if "id" not in raw or "question" not in raw:
        raise ValueError("eval item requires 'id' and 'question'")
    expected_behavior = str(raw.get("expected_behavior") or "answer")
    if expected_behavior not in _VALID_EXPECTED_BEHAVIORS:
        raise ValueError(
            f"item {raw.get('id')!r} has invalid expected_behavior: {expected_behavior!r}"
        )
    citations_raw = raw.get("citations")
    if citations_raw is None:
        citations_raw = []
    if not isinstance(citations_raw, list):
        raise ValueError(f"item {raw.get('id')!r} citations must be a list")
    citations = tuple(_parse_citation(c) for c in citations_raw)
    terms = raw.get("verified_absent_terms") or []
    if not isinstance(terms, list):
        raise ValueError(f"item {raw.get('id')!r} verified_absent_terms must be a list")
    choices_raw = raw.get("choices") or []
    if not isinstance(choices_raw, list):
        raise ValueError(f"item {raw.get('id')!r} choices must be a list")
    expected_answer_raw = raw.get("expected_answer")
    return EvalItem(
        id=str(raw["id"]),
        question=str(raw["question"]),
        expected_behavior=expected_behavior,
        expected_answer="" if expected_answer_raw is None else str(expected_answer_raw),
        citations=citations,
        category=str(raw.get("category") or "general"),
        content_type=str(raw.get("content_type") or "general"),
        difficulty=str(raw.get("difficulty") or "unknown"),
        verified_absent_terms=tuple(str(t) for t in terms),
        choices=tuple(str(c) for c in choices_raw),
    )


def _parse_citation(raw: Any) -> Citation:
    if not isinstance(raw, dict):
        raise ValueError("citation must be an object")
    source = raw.get("source")
    unit = raw.get("unit")
    page = raw.get("page")
    if not isinstance(source, str) or not source.strip():
        raise ValueError("citation source must be a non-empty string")
    if unit is None:
        raise ValueError("citation unit is required")
    unit_str = str(unit).strip()
    if not unit_str:
        raise ValueError("citation unit must be non-empty")
    if isinstance(page, bool) or not isinstance(page, int) or page < 1:
        raise ValueError("citation page must be a positive int")
    return Citation(source=source.strip(), unit=unit_str, page=page)


def _citation_keys_from_parents(
    parents: Sequence[ParentHit],
) -> set[tuple[str, str, int]]:
    keys: set[tuple[str, str, int]] = set()
    for parent in parents:
        for token in parent.pages:
            page = page_from_token(token, parent.unit)
            if page is None:
                continue
            keys.add((parent.source, parent.unit, page))
    return keys
