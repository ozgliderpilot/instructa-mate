"""Stage-5 eval harness + ablation scoring (#40).

Unit tests use in-memory fakes only — no network.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Sequence

import pytest

from instructamate.stage3_retrieve import GUIDE_SOURCES, ParentHit
from instructamate.stage4_qa import CANONICAL_REFUSAL, Citation, QaResult
from instructamate.stage5_eval import (
    AblationPoint,
    CompleterJudge,
    CorrectnessVerdict,
    DEFAULT_GOLDEN_SET,
    EvalItem,
    ItemEvalResult,
    JudgeVerdict,
    LangfuseTracer,
    NullTracer,
    judge_answer_correctness,
    judge_citation_faithfulness,
    judge_groundedness,
    load_golden_set,
    load_gpc_unit_tests,
    recall_at_k,
    render_sme_worksheet_markdown,
    retrieve_for_step,
    run_ablation_curve,
    sample_for_sme_review,
    score_refusal,
)


def _parent(
    *,
    id: str = "pilot:1:key-messages",
    source: str = "pilot",
    unit: str = "1",
    pages: tuple[str, ...] = ("1-2",),
    text: str = "body",
) -> ParentHit:
    return ParentHit(
        id=id,
        source=source,
        unit=unit,
        pages=pages,
        heading_path=("KEY MESSAGES",),
        text=text,
        content_type="key_messages",
    )


def test_recall_at_k_hits_when_gold_page_in_top_k_parents() -> None:
    retrieved = [
        _parent(id="pilot:1:a", pages=("1-2",)),
        _parent(id="pilot:9:b", source="pilot", unit="9", pages=("9-6",)),
    ]
    gold = [Citation(source="pilot", unit="1", page=2)]

    assert recall_at_k(retrieved, gold, k=1) == 1.0


def test_recall_at_k_misses_when_gold_only_beyond_k() -> None:
    retrieved = [
        _parent(id="trainer:5:a", source="trainer", unit="5", pages=("5-1",)),
        _parent(id="pilot:1:a", pages=("1-2",)),
    ]
    gold = [Citation(source="pilot", unit="1", page=2)]

    assert recall_at_k(retrieved, gold, k=1) == 0.0
    assert recall_at_k(retrieved, gold, k=2) == 1.0


def test_recall_at_k_misses_wrong_source_same_page() -> None:
    retrieved = [_parent(source="trainer", unit="1", pages=("1-2",))]
    gold = [Citation(source="pilot", unit="1", page=2)]

    assert recall_at_k(retrieved, gold, k=1) == 0.0


def test_recall_at_k_empty_gold_is_zero() -> None:
    assert recall_at_k([_parent()], [], k=1) == 0.0


def test_score_refusal_detects_structured_refusal() -> None:
    refused = QaResult(grounded=False, answer=CANONICAL_REFUSAL, citations=())
    answered = QaResult(
        grounded=True,
        answer="The natural horizon.",
        citations=(Citation(source="pilot", unit="5", page=2),),
    )

    assert score_refusal(refused, "refuse") is True
    assert score_refusal(answered, "refuse") is False
    assert score_refusal(answered, "answer") is True
    assert score_refusal(refused, "answer") is False


def test_load_golden_set_normalizes_units_and_citations(tmp_path: Path) -> None:
    payload = {
        "version": 1,
        "items": [
            {
                "id": "g-1",
                "question": "Where is 9 o'clock?",
                "expected_behavior": "answer",
                "expected_answer": "Left.",
                "citations": [{"source": "pilot", "unit": 1, "page": 2}],
                "category": "self_check",
                "content_type": "self_check",
                "difficulty": "easy",
                "verified_absent_terms": [],
            },
            {
                "id": "g-2",
                "question": "What is ASK-21 VNE?",
                "expected_behavior": "refuse",
                "expected_answer": CANONICAL_REFUSAL,
                "citations": [],
                "category": "type_specific",
                "content_type": "self_check",
                "difficulty": "easy",
                "verified_absent_terms": ["VNE"],
            },
        ],
    }
    path = tmp_path / "golden.json"
    path.write_text(json.dumps(payload), encoding="utf-8")

    items = load_golden_set(path)

    assert len(items) == 2
    assert items[0].id == "g-1"
    assert items[0].citations == (Citation(source="pilot", unit="1", page=2),)
    assert items[1].expected_behavior == "refuse"
    assert items[1].citations == ()


def test_load_golden_set_default_path_has_answer_and_refuse() -> None:
    items = load_golden_set()
    behaviors = {item.expected_behavior for item in items}
    assert "answer" in behaviors
    assert "refuse" in behaviors
    assert all(isinstance(c.unit, str) for item in items for c in item.citations)


def test_retrieve_for_step_maps_fusion_and_reranker() -> None:
    parents = {
        "pilot:1:key-messages": {
            "_id": "pilot:1:key-messages",
            "kind": "parent",
            "source": "pilot",
            "unit": "1",
            "content_type": "key_messages",
            "heading_path": ["KEY MESSAGES"],
            "pages": ["1-2"],
            "text": "clock code",
        }
    }
    child_hits = [
        {"_id": "pilot:1:key-messages:c1", "parent_id": "pilot:1:key-messages"},
    ]
    collection = _CapturingCollection(child_hits=child_hits, parents=parents)
    embedder = _FakeQueryEmbedder()
    reranker = _IdentityReranker()

    vector_hits = retrieve_for_step(
        "vector", "q", collection, embedder, reranker=reranker
    )
    assert len(vector_hits) == 1
    assert collection.last_pipeline is not None
    assert "$vectorSearch" in collection.last_pipeline[0]
    assert "$rankFusion" not in collection.last_pipeline[0]
    assert reranker.calls == 0

    hybrid_hits = retrieve_for_step(
        "hybrid", "q", collection, embedder, reranker=reranker
    )
    assert len(hybrid_hits) == 1
    assert "$rankFusion" in collection.last_pipeline[0]
    assert reranker.calls == 0

    rerank_hits = retrieve_for_step(
        "hybrid_rerank", "q", collection, embedder, reranker=reranker
    )
    assert len(rerank_hits) == 1
    assert "$rankFusion" in collection.last_pipeline[0]
    assert reranker.calls == 1


def test_retrieve_for_step_hybrid_rerank_requires_reranker() -> None:
    with pytest.raises(ValueError, match="reranker"):
        retrieve_for_step(
            "hybrid_rerank",
            "q",
            _CapturingCollection(child_hits=[], parents={}),
            _FakeQueryEmbedder(),
            reranker=None,
        )


def test_judge_citation_faithfulness_parses_structured_verdict() -> None:
    parents = [_parent(text="9 o'clock is left.")]
    citations = (Citation(source="pilot", unit="1", page=2),)
    judge = _FixedJudge(
        {"faithful": True, "grounded": True, "rationale": "Cited page supports answer."}
    )

    verdict = judge_citation_faithfulness(
        question="Where is 9 o'clock?",
        answer="Left.",
        citations=citations,
        evidence=parents,
        judge=judge,
    )

    assert verdict == JudgeVerdict(
        faithful=True, grounded=True, rationale="Cited page supports answer."
    )
    assert "citation faithfulness" in judge.last_system.lower()


def test_judge_groundedness_parses_structured_verdict() -> None:
    parents = [_parent(text="Fly by attitude.")]
    judge = _FixedJudge(
        {
            "faithful": True,
            "grounded": False,
            "rationale": "Answer invents a speed limit.",
        }
    )

    verdict = judge_groundedness(
        question="What is VNE?",
        answer="VNE is 280 km/h.",
        parents=parents,
        judge=judge,
    )

    assert verdict.faithful is True
    assert verdict.grounded is False
    assert "groundedness" in judge.last_system.lower()


def test_judge_answer_correctness_compares_to_expected_answer() -> None:
    judge = _FixedJudge(
        {"correct": True, "rationale": "Same meaning as gold."}
    )

    verdict = judge_answer_correctness(
        question="Where is 9 o'clock?",
        answer="To the left.",
        expected_answer="Left.",
        judge=judge,
    )

    assert verdict == CorrectnessVerdict(correct=True, rationale="Same meaning as gold.")
    assert "correctness" in judge.last_system.lower()
    assert "Left." in judge.last_user
    assert "To the left." in judge.last_user


def test_run_ablation_curve_emits_three_points() -> None:
    items = [
        EvalItem(
            id="a-1",
            question="Where is 9 o'clock?",
            expected_behavior="answer",
            expected_answer="Left.",
            citations=(Citation(source="pilot", unit="1", page=2),),
            category="self_check",
            content_type="self_check",
            difficulty="easy",
            verified_absent_terms=(),
        ),
        EvalItem(
            id="r-1",
            question="What is ASK-21 VNE?",
            expected_behavior="refuse",
            expected_answer=CANONICAL_REFUSAL,
            citations=(),
            category="type_specific",
            content_type="self_check",
            difficulty="easy",
            verified_absent_terms=("VNE",),
        ),
    ]
    parents = {
        "pilot:1:key-messages": {
            "_id": "pilot:1:key-messages",
            "kind": "parent",
            "source": "pilot",
            "unit": "1",
            "content_type": "key_messages",
            "heading_path": ["KEY MESSAGES"],
            "pages": ["1-2"],
            "text": "9 o'clock is left.",
        }
    }
    child_hits = [
        {"_id": "pilot:1:key-messages:c1", "parent_id": "pilot:1:key-messages"},
    ]
    collection = _CapturingCollection(child_hits=child_hits, parents=parents)
    completer = _BehaviorCompleter()
    judge = _PromptAwareJudge()
    tracer = _RecordingTracer()
    progress: list[ItemEvalResult] = []

    points = run_ablation_curve(
        items,
        collection,
        embedder=_FakeQueryEmbedder(),
        completer=completer,
        judge=judge,
        reranker=_IdentityReranker(),
        k=10,
        tracer=tracer,
        on_item=progress.append,
    )

    assert [p.step for p in points] == ["vector", "hybrid", "hybrid_rerank"]
    assert all(isinstance(p, AblationPoint) for p in points)
    assert all(p.recall_at_k == 1.0 for p in points)
    assert all(p.refusal_accuracy == 1.0 for p in points)
    assert all(p.faithfulness == 1.0 for p in points)
    assert all(p.groundedness == 1.0 for p in points)
    assert all(p.correctness == 1.0 for p in points)
    assert tracer.started is True
    assert tracer.ended is True
    assert len(tracer.item_traces) == 6  # 2 items × 3 steps
    assert len(progress) == 6
    answered = [r for r in progress if r.item.id == "a-1"]
    assert answered[0].result is not None
    assert answered[0].result.answer == "Left."
    assert answered[0].correct is True
    assert answered[0].index == 1
    assert answered[0].total == 2


def test_null_tracer_is_safe_noop() -> None:
    tracer = NullTracer()
    run = tracer.start_run("curve", {"k": 10})
    tracer.trace_item(step="vector", item_id="x", recall=1.0)
    tracer.end_run()
    assert run is None


def test_completer_judge_delegates_to_completer() -> None:
    completer = _FixedCompleterForJudge('{"faithful": false, "grounded": true, "rationale": "x"}')
    judge = CompleterJudge(completer)
    assert judge.judge("sys", "usr") == completer.payload
    assert completer.last_system == "sys"


def test_langfuse_tracer_records_item_scores() -> None:
    client = _FakeLangfuseClient()
    tracer = LangfuseTracer(client=client)

    tracer.start_run("ablation_curve", {"k": 10})
    tracer.trace_item(
        step="hybrid",
        item_id="a-1",
        recall=1.0,
        refusal_ok=True,
        faithful=True,
        grounded=False,
    )
    tracer.end_run()

    assert client.flushed is True
    assert client.root.entered is True
    assert client.root.exited is True
    assert len(client.root.child_scores) == 4
    names = {s["name"] for s in client.root.child_scores}
    assert names == {"recall", "refusal_ok", "faithful", "grounded"}


def test_langfuse_tracer_records_correct_score() -> None:
    client = _FakeLangfuseClient()
    tracer = LangfuseTracer(client=client)
    tracer.start_run("ablation_curve", {"k": 10})
    tracer.trace_item(step="vector", item_id="a-1", correct=True)
    tracer.end_run()
    assert client.root.child_scores == [
        {"name": "correct", "value": 1.0, "data_type": "NUMERIC"}
    ]


def test_load_gpc_unit_tests_real_evals_dir() -> None:
    gpc_files = sorted(DEFAULT_GOLDEN_SET.parent.glob("gpc_unit_tests_*.json"))
    assert len(gpc_files) == 23

    items = load_gpc_unit_tests()
    assert len(items) == 460
    assert len({item.id for item in items}) == 460
    assert all(isinstance(item, EvalItem) for item in items)
    assert all(item.id and item.question for item in items)
    assert all(isinstance(c.unit, str) and c.page >= 1 for item in items for c in item.citations)


def test_load_gpc_unit_tests_synthetic_dir_sorted_and_optional_fields(tmp_path: Path) -> None:
    file_b = {
        "version": 1,
        "items": [
            {
                "id": "gpc-b-1",
                "question": "What is low-tow?",
                "citations": [{"source": "pilot", "unit": "13A", "page": 2}],
                "choices": ["A", "B"],
            }
        ],
    }
    file_a = {
        "version": 1,
        "items": [
            {
                "id": "gpc-a-1",
                "question": "Where is 3 o'clock?",
                "expected_behavior": "answer",
                "expected_answer": "Right.",
                "citations": [{"source": "pilot", "unit": 1, "page": 2}],
                "category": "clock_code",
                "content_type": "theory",
                "difficulty": "easy",
            },
            {
                "id": "gpc-a-2",
                "question": "Minimal item without optional fields?",
            },
        ],
    }
    # Non-matching JSON file should be ignored.
    (tmp_path / "golden_set.json").write_text(json.dumps({"items": []}), encoding="utf-8")
    (tmp_path / "gpc_unit_tests_unit9.json").write_text(json.dumps(file_b), encoding="utf-8")
    (tmp_path / "gpc_unit_tests_unit1.json").write_text(json.dumps(file_a), encoding="utf-8")

    items = load_gpc_unit_tests(tmp_path)

    assert [item.id for item in items] == ["gpc-a-1", "gpc-a-2", "gpc-b-1"]
    assert items[0].citations == (Citation(source="pilot", unit="1", page=2),)
    assert items[1].expected_behavior == "answer"
    assert items[1].expected_answer == ""
    assert items[1].citations == ()
    assert items[1].verified_absent_terms == ()
    assert items[2].citations == (Citation(source="pilot", unit="13A", page=2),)


def test_retrieve_for_step_forwards_sources() -> None:
    parents = {
        "pilot:1:key-messages": {
            "_id": "pilot:1:key-messages",
            "kind": "parent",
            "source": "pilot",
            "unit": "1",
            "content_type": "key_messages",
            "heading_path": ["KEY MESSAGES"],
            "pages": ["1-2"],
            "text": "clock code",
        }
    }
    child_hits = [
        {"_id": "pilot:1:key-messages:c1", "parent_id": "pilot:1:key-messages"},
    ]
    collection = _CapturingCollection(child_hits=child_hits, parents=parents)
    embedder = _FakeQueryEmbedder()
    reranker = _IdentityReranker()

    retrieve_for_step("vector", "q", collection, embedder, sources=GUIDE_SOURCES)
    assert collection.last_pipeline is not None
    assert collection.last_pipeline[0]["$vectorSearch"]["filter"]["source"] == {
        "$in": ["pilot", "trainer"]
    }

    retrieve_for_step("hybrid", "q", collection, embedder, sources=GUIDE_SOURCES)
    assert collection.last_pipeline is not None
    rank_inputs = collection.last_pipeline[0]["$rankFusion"]["input"]["pipelines"]
    assert rank_inputs["vector"][0]["$vectorSearch"]["filter"]["source"] == {
        "$in": ["pilot", "trainer"]
    }
    assert {"in": {"path": "source", "value": ["pilot", "trainer"]}} in (
        rank_inputs["fullText"][0]["$search"]["compound"]["filter"]
    )

    retrieve_for_step(
        "hybrid_rerank",
        "q",
        collection,
        embedder,
        reranker=reranker,
        sources=("pilot",),
    )
    assert collection.last_pipeline is not None
    rank_inputs = collection.last_pipeline[0]["$rankFusion"]["input"]["pipelines"]
    assert rank_inputs["vector"][0]["$vectorSearch"]["filter"]["source"] == {
        "$in": ["pilot"]
    }

    # Default sources=None leaves source filter unset.
    retrieve_for_step("vector", "q", collection, embedder)
    assert collection.last_pipeline is not None
    assert "source" not in collection.last_pipeline[0]["$vectorSearch"]["filter"]


def test_run_ablation_curve_forwards_sources_to_all_steps() -> None:
    items = [
        EvalItem(
            id="a-1",
            question="Where is 9 o'clock?",
            expected_behavior="answer",
            expected_answer="Left.",
            citations=(Citation(source="pilot", unit="1", page=2),),
            category="clock_code",
            content_type="theory",
            difficulty="easy",
            verified_absent_terms=(),
        )
    ]
    parents = {
        "pilot:1:key-messages": {
            "_id": "pilot:1:key-messages",
            "kind": "parent",
            "source": "pilot",
            "unit": "1",
            "content_type": "key_messages",
            "heading_path": ["KEY MESSAGES"],
            "pages": ["1-2"],
            "text": "9 o'clock is left.",
        }
    }
    child_hits = [
        {"_id": "pilot:1:key-messages:c1", "parent_id": "pilot:1:key-messages"},
    ]
    collection = _CapturingCollection(child_hits=child_hits, parents=parents)

    run_ablation_curve(
        items,
        collection,
        embedder=_FakeQueryEmbedder(),
        reranker=_IdentityReranker(),
        sources=GUIDE_SOURCES,
    )

    assert len(collection.pipelines) == 3
    vector_pipeline, hybrid_pipeline, rerank_pipeline = collection.pipelines
    assert vector_pipeline[0]["$vectorSearch"]["filter"]["source"] == {
        "$in": ["pilot", "trainer"]
    }
    for pipe in (hybrid_pipeline, rerank_pipeline):
        rank_inputs = pipe[0]["$rankFusion"]["input"]["pipelines"]
        assert rank_inputs["vector"][0]["$vectorSearch"]["filter"]["source"] == {
            "$in": ["pilot", "trainer"]
        }
        assert {"in": {"path": "source", "value": ["pilot", "trainer"]}} in (
            rank_inputs["fullText"][0]["$search"]["compound"]["filter"]
        )


def _eval_row(
    item_id: str,
    *,
    step: str = "hybrid_rerank",
    index: int = 1,
    total: int = 10,
    category: str = "clock_code",
    expected_behavior: str = "answer",
    recall: float | None = 1.0,
    refusal_ok: bool | None = True,
    faithful: bool | None = True,
    grounded: bool | None = True,
    correct: bool | None = True,
    result: QaResult | None = None,
) -> ItemEvalResult:
    item = EvalItem(
        id=item_id,
        question=f"Question for {item_id}?",
        expected_behavior=expected_behavior,
        expected_answer=f"Expected for {item_id}.",
        citations=(Citation(source="pilot", unit="1", page=2),)
        if expected_behavior == "answer"
        else (),
        category=category,
        content_type="theory",
        difficulty="easy",
        verified_absent_terms=(),
    )
    qa = (
        result
        if result is not None
        else QaResult(
            grounded=True,
            answer=f"Answer for {item_id}.",
            citations=(Citation(source="pilot", unit="1", page=2),),
        )
    )
    return ItemEvalResult(
        step=step,  # type: ignore[arg-type]
        index=index,
        total=total,
        item=item,
        result=qa,
        recall=recall,
        refusal_ok=refusal_ok,
        faithful=faithful,
        grounded=grounded,
        correct=correct,
    )


def test_sample_for_sme_review_empty_and_small_pools() -> None:
    assert sample_for_sme_review([]) == []

    one_row = [_eval_row("only-1", step="hybrid_rerank")]
    assert sample_for_sme_review(one_row, fraction=0.2) == one_row

    # Non-matching step yields empty list.
    assert sample_for_sme_review(one_row, step="vector") == []

    # Invalid fraction raises.
    with pytest.raises(ValueError, match="fraction"):
        sample_for_sme_review(one_row, fraction=0.0)


def test_sample_for_sme_review_determinism_and_step_filtering() -> None:
    rows = [
        _eval_row(f"v-{i}", step="vector", index=i, category=f"cat_{i % 3}")
        for i in range(1, 11)
    ] + [
        _eval_row(f"hr-{i}", step="hybrid_rerank", index=i, category=f"cat_{i % 3}")
        for i in range(1, 21)
    ]

    first = sample_for_sme_review(rows, fraction=0.2, seed=42, step="hybrid_rerank")
    second = sample_for_sme_review(rows, fraction=0.2, seed=42, step="hybrid_rerank")
    assert len(first) == 4
    assert [r.item.id for r in first] == [r.item.id for r in second]
    assert all(r.step == "hybrid_rerank" for r in first)

    all_steps = sample_for_sme_review(rows, fraction=0.2, seed=42, step=None)
    assert len(all_steps) == 6
    assert {r.step for r in all_steps} == {"vector", "hybrid_rerank"}


def test_sample_for_sme_review_prioritizes_failures_and_stratifies_passes() -> None:
    # 5 failures (one per metric failure mode) + 15 passing items across 3 categories
    # Budget for 20 items at 0.3 = 6 items -> up to 3 failures + 3 stratified passes.
    failing_rows = [
        _eval_row("f-recall", index=1, category="cat_a", recall=0.0),
        _eval_row("f-refusal", index=2, category="cat_b", refusal_ok=False, expected_behavior="refuse"),
        _eval_row("f-faith", index=3, category="cat_c", faithful=False),
        _eval_row("f-ground", index=4, category="cat_a", grounded=False),
        _eval_row("f-correct", index=5, category="cat_b", correct=False),
    ]
    passing_rows = [
        _eval_row(f"p-a-{i}", index=5 + i, category="cat_a", expected_behavior="answer")
        for i in range(1, 6)
    ] + [
        _eval_row(f"p-b-{i}", index=10 + i, category="cat_b", expected_behavior="answer")
        for i in range(1, 6)
    ] + [
        _eval_row(
            f"p-c-{i}",
            index=15 + i,
            category="cat_c",
            expected_behavior="refuse",
            recall=None,
            faithful=None,
            grounded=None,
            correct=None,
        )
        for i in range(1, 6)
    ]
    rows = failing_rows + passing_rows

    sampled = sample_for_sme_review(rows, fraction=0.3, seed=42)
    assert len(sampled) == 6

    sampled_ids = {r.item.id for r in sampled}
    fail_ids = {r.item.id for r in failing_rows}
    pass_ids = {r.item.id for r in passing_rows}

    assert len(sampled_ids & fail_ids) == 3  # half budget prioritized to failures
    sampled_passes = [r for r in sampled if r.item.id in pass_ids]
    assert len(sampled_passes) == 3
    # Stratified across all 3 passing (category, expected_behavior) strata
    assert {(r.item.category, r.item.expected_behavior) for r in sampled_passes} == {
        ("cat_a", "answer"),
        ("cat_b", "answer"),
        ("cat_c", "refuse"),
    }


def test_render_sme_worksheet_markdown_contains_all_required_fields() -> None:
    empty_md = render_sme_worksheet_markdown([])
    assert "# SME Calibration Worksheet" in empty_md

    row_qa = _eval_row(
        "gpc-u1-01",
        category="lookout_priority",
        expected_behavior="answer",
        recall=1.0,
        refusal_ok=True,
        faithful=True,
        grounded=True,
        correct=False,
    )
    row_no_qa = ItemEvalResult(
        step="vector",
        index=2,
        total=2,
        item=row_qa.item,
        result=None,
        recall=0.0,
        refusal_ok=None,
        faithful=None,
        grounded=None,
        correct=None,
    )

    md = render_sme_worksheet_markdown([row_qa, row_no_qa])

    assert "# SME Calibration Worksheet" in md
    assert "gpc-u1-01" in md
    assert "Question for gpc-u1-01?" in md
    assert "Expected for gpc-u1-01." in md
    assert "answer" in md
    assert "Answer for gpc-u1-01." in md
    assert "pilot:1:p2" in md
    assert "recall=1.00" in md
    assert "correct=FAIL" in md
    assert "(no Q&A)" in md
    assert "- [ ] Agree with judge" in md
    assert "- [ ] Disagree — note:" in md
    assert "**SME correctness rating:**" in md


def test_load_gpc_unit_tests_natural_sort_and_preserves_mcq_choices() -> None:
    items = load_gpc_unit_tests()
    # Natural numeric unit order: unit 1 comes before unit 2, which comes before unit 10.
    unit_order: list[str] = []
    for item in items:
        prefix = item.id.split("-")[1]  # e.g. u1, u2, u10
        if not unit_order or unit_order[-1] != prefix:
            unit_order.append(prefix)
    assert unit_order.index("u1") < unit_order.index("u2") < unit_order.index("u10")

    u1_04 = next(item for item in items if item.id == "gpc-u1-04")
    assert len(u1_04.choices) >= 3
    assert any("Ventilation" in c for c in u1_04.choices)


def test_format_eval_question_and_mcq_ablation_keeps_retrieval_query_clean() -> None:
    from instructamate.stage5_eval import format_eval_question

    mcq_item = EvalItem(
        id="gpc-u1-04",
        question="Which of the following is NOT listed as a factor restricting vision?",
        expected_behavior="answer",
        expected_answer="Ventilation air-flow noise.",
        citations=(Citation("pilot", "1", 3),),
        category="vision",
        content_type="theory",
        difficulty="easy",
        verified_absent_terms=(),
        choices=("Dirty canopy.", "Ventilation air-flow noise.", "Glare."),
    )
    formatted = format_eval_question(mcq_item)
    assert "Choices:" in formatted
    assert "- Ventilation air-flow noise." in formatted

    recorded_embed_queries: list[str] = []
    recorded_qa_prompts: list[str] = []

    class _RecordingEmbedder:
        def embed_query(self, text: str) -> list[float]:
            recorded_embed_queries.append(text)
            return [0.1, 0.2, 0.3]

    class _RecordingCompleter:
        def complete(self, system: str, user: str) -> str:
            del system
            recorded_qa_prompts.append(user)
            return json.dumps(
                {
                    "grounded": True,
                    "answer": "Ventilation air-flow noise.",
                    "citations": [{"source": "pilot", "unit": "1", "page": 3}],
                }
            )

    class _RecordingJudge:
        def judge(self, system: str, user: str) -> str:
            del user
            if "expected answer" in system.lower() or "gold answer" in system.lower():
                return json.dumps({"correct": True, "rationale": "Matches MCQ option."})
            return json.dumps(
                {"faithful": True, "grounded": True, "rationale": "Cited page supports claim."}
            )

    parent_doc = {
        "_id": "pilot:1:vision",
        "kind": "parent",
        "source": "pilot",
        "unit": "1",
        "pages": ["1-3"],
        "heading_path": ["VISION"],
        "text": "Dirty canopy and glare restrict vision.",
        "content_type": "theory",
    }
    collection = _CapturingCollection(
        child_hits=[{"_id": "pilot:1:vision:c1", "parent_id": "pilot:1:vision"}],
        parents={"pilot:1:vision": parent_doc},
    )
    rows: list[ItemEvalResult] = []
    run_ablation_curve(
        [mcq_item],
        collection,
        embedder=_RecordingEmbedder(),
        completer=_RecordingCompleter(),
        judge=_RecordingJudge(),
        reranker=_IdentityReranker(),
        on_item=rows.append,
    )

    # Retrieval uses clean stem (no distractor words); Q&A receives choices.
    assert recorded_embed_queries == [mcq_item.question] * 3
    assert all("Ventilation air-flow noise." in p for p in recorded_qa_prompts)
    assert len(rows) == 3
    assert rows[0].faithfulness_rationale == "Cited page supports claim."
    assert rows[0].correctness_rationale == "Matches MCQ option."

    worksheet = render_sme_worksheet_markdown(rows[:1])
    assert "**Choices:**" in worksheet
    assert "**Judge rationales:**" in worksheet
    assert "Matches MCQ option." in worksheet


def test_parse_eval_item_rejects_invalid_expected_behavior(tmp_path: Path) -> None:
    bad = tmp_path / "golden.json"
    bad.write_text(
        json.dumps(
            {
                "items": [
                    {
                        "id": "bad-1",
                        "question": "Q?",
                        "expected_behavior": "typo_behavior",
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="invalid expected_behavior"):
        load_golden_set(bad)


def test_run_eval_ablation_cli_validates_sme_fraction_before_api_calls(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import importlib.util
    import sys

    script_path = Path(__file__).resolve().parents[1] / "scripts" / "run_eval_ablation.py"
    spec = importlib.util.spec_from_file_location("run_eval_ablation_cli", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    monkeypatch.setattr(sys, "argv", ["run_eval_ablation.py", "--sme-fraction", "20"])
    monkeypatch.delenv("MONGODB_URI", raising=False)
    monkeypatch.delenv("VOYAGE_API_KEY", raising=False)
    assert mod.main() == 2


class _FakeQueryEmbedder:
    def embed_query(self, text: str) -> list[float]:
        del text
        return [0.1, 0.2, 0.3]


class _IdentityReranker:
    def __init__(self) -> None:
        self.calls = 0

    def rerank(
        self,
        query: str,
        documents: Sequence[str],
        *,
        top_k: int | None = None,
    ) -> list[int]:
        del query
        self.calls += 1
        limit = len(documents) if top_k is None else min(top_k, len(documents))
        return list(range(limit))


class _CapturingCollection:
    def __init__(
        self,
        *,
        child_hits: list[dict[str, Any]],
        parents: dict[str, dict[str, Any]],
    ) -> None:
        self.child_hits = child_hits
        self.parents = parents
        self.last_pipeline: list[dict[str, Any]] | None = None
        self.pipelines: list[list[dict[str, Any]]] = []

    def aggregate(self, pipeline: Sequence[dict[str, Any]]):
        captured = list(pipeline)
        self.last_pipeline = captured
        self.pipelines.append(captured)
        return list(self.child_hits)

    def find(self, filter: dict[str, Any], projection: dict | None = None):
        del projection
        for parent_id in filter.get("_id", {}).get("$in", []):
            doc = self.parents.get(parent_id)
            if doc is not None:
                yield dict(doc)


class _FixedJudge:
    def __init__(self, payload: dict[str, Any]) -> None:
        self.payload = payload
        self.last_system = ""
        self.last_user = ""

    def judge(self, system: str, user: str) -> str:
        self.last_system = system
        self.last_user = user
        return json.dumps(self.payload)


class _PromptAwareJudge:
    """Returns verdict JSON shaped for the active judge prompt."""

    def __init__(self) -> None:
        self.last_system = ""
        self.last_user = ""

    def judge(self, system: str, user: str) -> str:
        self.last_system = system
        self.last_user = user
        if "correctness" in system.lower():
            return json.dumps({"correct": True, "rationale": "matches gold"})
        return json.dumps(
            {"faithful": True, "grounded": True, "rationale": "ok"}
        )


class _BehaviorCompleter:
    """Grounds clock-code questions; refuses everything else."""

    def complete(self, system: str, user: str) -> str:
        del system
        question = user
        if "Question:\n" in user:
            question = user.split("Question:\n", 1)[1].split("\n\n", 1)[0]
        q = question.lower()
        if "9 o'clock" in q or "9 o’clock" in q:
            return json.dumps(
                {
                    "grounded": True,
                    "answer": "Left.",
                    "citations": [{"source": "pilot", "unit": "1", "page": 2}],
                }
            )
        return json.dumps({"grounded": False})


class _RecordingTracer:
    def __init__(self) -> None:
        self.started = False
        self.ended = False
        self.item_traces: list[dict[str, Any]] = []

    def start_run(self, name: str, metadata: dict[str, Any]) -> Any:
        del name, metadata
        self.started = True
        return "run"

    def trace_item(self, *, step: str, item_id: str, **payload: Any) -> None:
        self.item_traces.append({"step": step, "item_id": item_id, **payload})

    def end_run(self) -> None:
        self.ended = True


class _FixedCompleterForJudge:
    def __init__(self, payload: str) -> None:
        self.payload = payload
        self.last_system = ""
        self.last_user = ""

    def complete(self, system: str, user: str) -> str:
        self.last_system = system
        self.last_user = user
        return self.payload


class _FakeObservation:
    def __init__(self) -> None:
        self.entered = False
        self.exited = False
        self.child_scores: list[dict[str, Any]] = []
        self._child: _FakeObservation | None = None

    def __enter__(self) -> _FakeObservation:
        self.entered = True
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        del exc_type, exc, tb
        self.exited = True

    def start_as_current_observation(self, **kwargs: Any) -> _FakeObservation:
        del kwargs
        child = _FakeObservation()
        self._child = child
        original_score = child.score

        def _score(**score_kwargs: Any) -> None:
            self.child_scores.append(score_kwargs)
            original_score(**score_kwargs)

        child.score = _score  # type: ignore[method-assign]
        return child

    def score(self, **kwargs: Any) -> None:
        del kwargs


class _FakeLangfuseClient:
    def __init__(self) -> None:
        self.root = _FakeObservation()
        self.flushed = False

    def start_as_current_observation(self, **kwargs: Any) -> _FakeObservation:
        del kwargs
        return self.root

    def flush(self) -> None:
        self.flushed = True

