"""Stage-4 Generated Patter: grounded restyling, claim verification, held-out eval.

Unit tests use in-memory fakes and committed Markdown only — no network.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Sequence

from instructamate.stage2_chunker import SECONDARY_CONTENT_TYPES
from instructamate.stage3_retrieve import ParentHit
from instructamate.stage4_qa import Citation
from instructamate.stage4_patter import (
    AI_PATTER_DISCLAIMER,
    GROUNDING_CONTENT_TYPES,
    GeneratedPatterResult,
    HeldOutPatterCase,
    PatterEvalVerdict,
    PatterLine,
    extract_held_out_cases,
    generate_patter_for_exercise,
    generate_patter_from_parents,
    judge_held_out_patter,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
UNIT_05_TRAINER_MD = REPO_ROOT / "corpus" / "md" / "trainer" / "unit-05.md"


def _elevator_grounding() -> list[ParentHit]:
    return [
        ParentHit(
            id="trainer:5:flight-exercises:elevator",
            source="trainer",
            unit="5",
            pages=("5-5",),
            heading_path=("FLIGHT EXERCISES", "Elevator"),
            text=(
                "Demonstrate attitude through reference to the horizon straight ahead. "
                "Demonstrate use of the elevator while letting the student follow through."
            ),
            content_type="exercise",
        ),
        ParentHit(
            id="trainer:1:airmanship",
            source="trainer",
            unit="1",
            pages=("1-3",),
            heading_path=("THREAT AND ERROR MANAGEMENT",),
            text="Conduct a full scan and targeted lookout before any control input.",
            content_type="airmanship",
        ),
    ]


def _style_exemplar_hit(*, page: str = "5-6") -> ParentHit:
    return ParentHit(
        id="trainer:5:flight-exercises:elevator:suggested-patter",
        source="trainer",
        unit="5",
        pages=(page,),
        heading_path=("FLIGHT EXERCISES", "Elevator", "Suggested Patter"),
        text="SEE the nose go down as I ease the stick forward. HEAR the air noise increase.",
        content_type="reference_patter",
    )


def test_grounding_content_types_exclude_reference_patter_and_secondaries():
    assert GROUNDING_CONTENT_TYPES == frozenset(
        {
            "exercise",
            "briefing",
            "theory",
            "key_messages",
            "common_problems",
            "airmanship",
        }
    )
    assert "reference_patter" not in GROUNDING_CONTENT_TYPES
    assert GROUNDING_CONTENT_TYPES.isdisjoint(SECONDARY_CONTENT_TYPES)


def test_happy_path_per_line_and_deduplicated_top_level_citations():
    completer = _FixedCompleter(
        {
            "grounded": True,
            "lines": [
                {
                    "text": "First, let's check our lookout ahead and around.",
                    "citations": [{"source": "trainer", "unit": "1", "page": 3}],
                },
                {
                    "text": "Look ahead at the horizon and follow through lightly on the stick.",
                    "citations": [
                        {"source": "trainer", "unit": "5", "page": 5},
                        {"source": "trainer", "unit": "5", "page": 5},
                    ],
                },
                {
                    "text": "Keep scanning as we return the nose to the horizon attitude.",
                    "citations": [
                        {"source": "trainer", "unit": "1", "page": 3},
                        {"source": "trainer", "unit": "5", "page": 5},
                    ],
                },
            ],
        }
    )

    result = generate_patter_from_parents(
        "Elevator primary effect",
        grounding_parents=_elevator_grounding(),
        completer=completer,
        style_exemplars=[_style_exemplar_hit(page="5-6")],
    )

    assert result.grounded is True
    assert result.provenance == "generated"
    assert result.disclaimer == AI_PATTER_DISCLAIMER
    assert "AI-generated" in result.disclaimer
    assert "Reference Patter" in result.disclaimer
    assert result.exercise == "Elevator primary effect"
    assert result.lines == (
        PatterLine(
            text="First, let's check our lookout ahead and around.",
            citations=(Citation(source="trainer", unit="1", page=3),),
        ),
        PatterLine(
            text="Look ahead at the horizon and follow through lightly on the stick.",
            citations=(Citation(source="trainer", unit="5", page=5),),
        ),
        PatterLine(
            text="Keep scanning as we return the nose to the horizon attitude.",
            citations=(
                Citation(source="trainer", unit="1", page=3),
                Citation(source="trainer", unit="5", page=5),
            ),
        ),
    )
    assert result.citations == (
        Citation(source="trainer", unit="1", page=3),
        Citation(source="trainer", unit="5", page=5),
    )
    assert "STYLE ONLY" in completer.last_user
    assert "SEE the nose go down" in completer.last_user
    assert "DO NOT CITE" in completer.last_user


def test_fenced_json_completion_is_accepted():
    payload = json.dumps(
        {
            "grounded": True,
            "lines": [
                {
                    "text": "Look ahead at the horizon.",
                    "citations": [{"source": "trainer", "unit": "5", "page": 5}],
                }
            ],
        }
    )
    completer = _RawCompleter(f"```json\n{payload}\n```")

    result = generate_patter_from_parents(
        "Elevator",
        grounding_parents=_elevator_grounding(),
        completer=completer,
    )

    assert result.grounded is True
    assert len(result.lines) == 1


def test_empty_grounding_parents_fail_closed_without_calling_completer():
    result = generate_patter_from_parents(
        "Elevator",
        grounding_parents=[],
        completer=_UnusedCompleter(),
    )

    assert result == GeneratedPatterResult(
        grounded=False,
        provenance="generated",
        disclaimer=AI_PATTER_DISCLAIMER,
        exercise="Elevator",
        lines=(),
        citations=(),
    )


def test_malformed_json_fails_closed():
    result = generate_patter_from_parents(
        "Elevator",
        grounding_parents=_elevator_grounding(),
        completer=_RawCompleter("not json at all"),
    )

    assert result.grounded is False
    assert result.provenance == "generated"
    assert result.disclaimer == AI_PATTER_DISCLAIMER
    assert result.lines == ()
    assert result.citations == ()


def test_model_ungrounded_response_fails_closed():
    result = generate_patter_from_parents(
        "MacCready ring setting",
        grounding_parents=_elevator_grounding(),
        completer=_FixedCompleter({"grounded": False}),
    )

    assert result.grounded is False
    assert result.lines == ()
    assert result.citations == ()


def test_empty_lines_fail_closed():
    result = generate_patter_from_parents(
        "Elevator",
        grounding_parents=_elevator_grounding(),
        completer=_FixedCompleter({"grounded": True, "lines": []}),
    )

    assert result.grounded is False
    assert result.lines == ()
    assert result.citations == ()


def test_line_with_empty_citations_fails_closed():
    result = generate_patter_from_parents(
        "Elevator",
        grounding_parents=_elevator_grounding(),
        completer=_FixedCompleter(
            {
                "grounded": True,
                "lines": [
                    {
                        "text": "Look ahead at the horizon.",
                        "citations": [{"source": "trainer", "unit": "5", "page": 5}],
                    },
                    {
                        "text": "Ease the stick forward smoothly.",
                        "citations": [],
                    },
                ],
            }
        ),
    )

    assert result.grounded is False
    assert result.lines == ()
    assert result.citations == ()


def test_citation_to_nonexistent_page_fails_closed():
    result = generate_patter_from_parents(
        "Elevator",
        grounding_parents=_elevator_grounding(),
        completer=_FixedCompleter(
            {
                "grounded": True,
                "lines": [
                    {
                        "text": "Look ahead at the horizon.",
                        "citations": [{"source": "trainer", "unit": "5", "page": 99}],
                    }
                ],
            }
        ),
    )

    assert result.grounded is False
    assert result.lines == ()
    assert result.citations == ()


def test_citation_pointing_only_to_style_exemplar_page_is_rejected():
    """Critical safety test: style_exemplars (reference_patter) are NEVER citable."""
    grounding = [
        ParentHit(
            id="trainer:5:flight-exercises:elevator",
            source="trainer",
            unit="5",
            pages=("5-5",),
            heading_path=("FLIGHT EXERCISES", "Elevator"),
            text="Demonstrate attitude through reference to the horizon straight ahead.",
            content_type="exercise",
        )
    ]
    # Exemplar is on page 5-6, which is NOT present in grounding_parents (5-5 only).
    exemplar = _style_exemplar_hit(page="5-6")

    completer = _FixedCompleter(
        {
            "grounded": True,
            "lines": [
                {
                    "text": "SEE the nose go down as I ease the stick forward.",
                    "citations": [{"source": "trainer", "unit": "5", "page": 6}],
                }
            ],
        }
    )

    result = generate_patter_from_parents(
        "Elevator",
        grounding_parents=grounding,
        completer=completer,
        style_exemplars=[exemplar],
    )

    assert result.grounded is False
    assert result.provenance == "generated"
    assert result.disclaimer == AI_PATTER_DISCLAIMER
    assert result.lines == ()
    assert result.citations == ()


def test_non_grounding_content_types_filtered_from_grounding_parents():
    aim_hit = ParentHit(
        id="trainer:5:aim",
        source="trainer",
        unit="5",
        pages=("5-2",),
        heading_path=("AIM",),
        text="Develop effective reference to the horizon.",
        content_type="aim",
    )
    patter_hit = _style_exemplar_hit(page="5-6")

    # Only non-grounding parents -> filtered to empty -> completer never called.
    only_disallowed = generate_patter_from_parents(
        "Elevator",
        grounding_parents=[aim_hit, patter_hit],
        completer=_UnusedCompleter(),
    )
    assert only_disallowed.grounded is False

    # Mixed parents -> disallowed ones excluded from prompt AND uncitable.
    valid_hit = _elevator_grounding()[0]  # page 5-5
    completer_citing_aim = _FixedCompleter(
        {
            "grounded": True,
            "lines": [
                {
                    "text": "Develop effective reference to the horizon.",
                    "citations": [{"source": "trainer", "unit": "5", "page": 2}],
                }
            ],
        }
    )
    rejected = generate_patter_from_parents(
        "Elevator",
        grounding_parents=[aim_hit, patter_hit, valid_hit],
        completer=completer_citing_aim,
    )
    assert rejected.grounded is False
    assert "trainer:5:aim" not in completer_citing_aim.last_user
    assert "trainer:5:flight-exercises:elevator:suggested-patter" not in completer_citing_aim.last_user
    assert "trainer:5:flight-exercises:elevator" in completer_citing_aim.last_user


def test_generate_patter_for_exercise_uses_guide_sources_and_excludes_reference_patter_from_grounding():
    parents = {
        "trainer:5:flight-exercises:elevator": {
            "_id": "trainer:5:flight-exercises:elevator",
            "kind": "parent",
            "source": "trainer",
            "unit": "5",
            "content_type": "exercise",
            "heading_path": ["FLIGHT EXERCISES", "Elevator"],
            "pages": ["5-5"],
            "text": "Demonstrate attitude through reference to the horizon straight ahead.",
        },
        "trainer:5:flight-exercises:elevator:suggested-patter": {
            "_id": "trainer:5:flight-exercises:elevator:suggested-patter",
            "kind": "parent",
            "source": "trainer",
            "unit": "5",
            "content_type": "reference_patter",
            "heading_path": ["FLIGHT EXERCISES", "Elevator", "Suggested Patter"],
            "pages": ["5-6"],
            "text": "SEE the nose go down as I ease the stick forward.",
        },
    }
    child_hits = [
        {
            "_id": "trainer:5:flight-exercises:elevator:c1",
            "parent_id": "trainer:5:flight-exercises:elevator",
        },
        {
            "_id": "trainer:5:flight-exercises:elevator:suggested-patter:c1",
            "parent_id": "trainer:5:flight-exercises:elevator:suggested-patter",
        },
    ]
    collection = _RetrievingFakeCollection(child_hits=child_hits, parents=parents)

    # Valid citation against grounding page 5-5 succeeds; reference_patter is
    # filtered out at query time and NEVER auto-leaked into style_exemplars.
    ok_completer = _FixedCompleter(
        {
            "grounded": True,
            "lines": [
                {
                    "text": "Look ahead at the horizon for our pitch attitude.",
                    "citations": [{"source": "trainer", "unit": "5", "page": 5}],
                }
            ],
        }
    )
    ok_result = generate_patter_for_exercise(
        "Elevator",
        collection,
        embedder=_FakeQueryEmbedder(),
        completer=ok_completer,
    )
    assert ok_result.grounded is True
    assert ok_result.provenance == "generated"
    assert "STYLE ONLY" not in ok_completer.last_user
    vec_filter = collection.last_pipeline[0]["$rankFusion"]["input"]["pipelines"][
        "vector"
    ][0]["$vectorSearch"]["filter"]
    assert vec_filter["source"] == {"$in": ["pilot", "trainer"]}
    assert vec_filter["content_type"] == {"$in": sorted(GROUNDING_CONTENT_TYPES)}
    assert "reference_patter" not in vec_filter["content_type"]["$in"]

    # Attempting to cite the reference_patter page 5-6 fails closed.
    bad_completer = _FixedCompleter(
        {
            "grounded": True,
            "lines": [
                {
                    "text": "SEE the nose go down.",
                    "citations": [{"source": "trainer", "unit": "5", "page": 6}],
                }
            ],
        }
    )
    bad_result = generate_patter_for_exercise(
        "Elevator",
        collection,
        embedder=_FakeQueryEmbedder(),
        completer=bad_completer,
    )
    assert bad_result.grounded is False

    # Explicit style_exemplars from another exercise are labelled STYLE ONLY.
    other_exemplar = ParentHit(
        id="trainer:6:flight-exercises:further-effect:suggested-patter",
        source="trainer",
        unit="6",
        pages=("6-6",),
        heading_path=("FLIGHT EXERCISES", "Further Effect", "Suggested Patter"),
        text="SEE the nose yaw as we roll.",
        content_type="reference_patter",
    )
    ex_completer = _FixedCompleter(
        {
            "grounded": True,
            "lines": [
                {
                    "text": "Look ahead at the horizon.",
                    "citations": [{"source": "trainer", "unit": "5", "page": 5}],
                }
            ],
        }
    )
    ex_result = generate_patter_for_exercise(
        "Elevator",
        collection,
        embedder=_FakeQueryEmbedder(),
        completer=ex_completer,
        style_exemplars=(other_exemplar,),
    )
    assert ex_result.grounded is True
    assert "STYLE ONLY" in ex_completer.last_user
    assert "SEE the nose yaw" in ex_completer.last_user


def test_generate_patter_for_exercise_empty_query_skips_retrieval_and_llm():
    class _ForbiddenEmbedder:
        def embed_query(self, text: str) -> list[float]:
            raise AssertionError(f"embedder must not be called on empty query: {text!r}")

    class _ForbiddenCompleter:
        def complete(self, system: str, user: str) -> str:
            raise AssertionError(f"completer must not be called on empty query: {user!r}")

    collection = _RetrievingFakeCollection(child_hits=[], parents={})
    result = generate_patter_for_exercise(
        "   ",
        collection,
        embedder=_ForbiddenEmbedder(),
        completer=_ForbiddenCompleter(),
    )
    assert result.grounded is False
    assert collection.last_pipeline == []


def test_held_out_cases_and_judge_support_option_b_cross_unit_grounding():
    pilot_u5 = UNIT_05_TRAINER_MD.parents[1] / "pilot" / "unit-05.md"
    cases = extract_held_out_cases(UNIT_05_TRAINER_MD, related_md_paths=[pilot_u5])
    assert len(cases) == 3
    sources_in_grounding = {p.source for p in cases[0].grounding_parents}
    assert sources_in_grounding == {"trainer", "pilot"}
    assert all(p.content_type != "reference_patter" for p in cases[0].grounding_parents)

    extra_parent = ParentHit(
        id="trainer:1:key-messages",
        source="trainer",
        unit="1",
        pages=("1-2",),
        heading_path=("KEY MESSAGES",),
        text="Always maintain an effective lookout scan before manoeuvring.",
        content_type="key_messages",
    )
    generated = GeneratedPatterResult(
        grounded=True,
        provenance="generated",
        disclaimer=AI_PATTER_DISCLAIMER,
        exercise="Elevator",
        lines=(
            PatterLine(
                text="Scan the horizon ahead before pitching.",
                citations=(Citation("trainer", "1", 2),),
            ),
        ),
        citations=(Citation("trainer", "1", 2),),
    )
    judge_completer = _FixedCompleter(
        {
            "coverage": 4,
            "pedagogy_order": 5,
            "style_match": 4,
            "factual_grounding": 5,
            "overall_pass": True,
            "rationale": "Cross-unit lookout citation is supported.",
        }
    )
    verdict = judge_held_out_patter(
        cases[0],
        generated,
        judge_completer,
        extra_grounding_parents=(extra_parent,),
    )
    assert verdict.overall_pass is True
    assert "trainer:1:key-messages" in judge_completer.last_user


def test_extract_held_out_cases_on_real_unit_05_trainer_markdown():
    cases = extract_held_out_cases(UNIT_05_TRAINER_MD)

    assert [case.exercise_heading for case in cases] == ["Elevator", "Aileron", "Rudder"]

    for case in cases:
        assert case.source == "trainer"
        assert case.unit == "5"
        assert case.reference_patter.strip()
        assert case.reference_pages
        assert case.grounding_parents
        assert all(
            parent.content_type != "reference_patter"
            for parent in case.grounding_parents
        )
        assert all(
            parent.content_type in GROUNDING_CONTENT_TYPES
            for parent in case.grounding_parents
        )
        assert all(
            case.reference_patter not in parent.text
            for parent in case.grounding_parents
        )


def test_extract_held_out_cases_returns_empty_when_no_reference_patter(tmp_path: Path):
    md = tmp_path / "unit-99.md"
    md.write_text(
        "---\n"
        "source: trainer\n"
        "unit: 99\n"
        "unit_name: Synthetic\n"
        'revision: "1.0"\n'
        "---\n\n"
        "# Unit 99 — Synthetic\n\n"
        "<!-- page: 99-1 -->\n\n"
        "## FLIGHT EXERCISES\n"
        "<!-- content_type: exercise -->\n\n"
        "Demonstrate straight flight.\n",
        encoding="utf-8",
    )

    assert extract_held_out_cases(md) == []


def test_judge_held_out_patter_parses_valid_rubric_json():
    case = HeldOutPatterCase(
        source="trainer",
        unit="5",
        exercise_heading="Elevator",
        reference_patter="SEE the nose go down as I ease the stick forward.",
        reference_pages=("5-5", "5-6"),
        grounding_parents=tuple(_elevator_grounding()),
    )
    generated = GeneratedPatterResult(
        grounded=True,
        provenance="generated",
        disclaimer=AI_PATTER_DISCLAIMER,
        exercise="Elevator",
        lines=(
            PatterLine(
                text="Look ahead at the horizon and follow through lightly on the stick.",
                citations=(Citation(source="trainer", unit="5", page=5),),
            ),
        ),
        citations=(Citation(source="trainer", unit="5", page=5),),
    )
    completer = _FixedCompleter(
        {
            "coverage": 4,
            "pedagogy_order": 5,
            "style_match": 4,
            "factual_grounding": 5,
            "overall_pass": True,
            "rationale": "Accurate, concise, ready to brief with minor tweaks.",
        }
    )

    verdict = judge_held_out_patter(case, generated, completer)

    assert verdict == PatterEvalVerdict(
        coverage=4,
        pedagogy_order=5,
        style_match=4,
        factual_grounding=5,
        overall_pass=True,
        rationale="Accurate, concise, ready to brief with minor tweaks.",
    )
    assert "SEE the nose go down" in completer.last_user
    assert "Look ahead at the horizon" in completer.last_user
    assert "Elevator" in completer.last_user


def test_judge_held_out_patter_fails_closed_on_malformed_or_invalid_json():
    case = HeldOutPatterCase(
        source="trainer",
        unit="5",
        exercise_heading="Elevator",
        reference_patter="SEE the nose go down.",
        reference_pages=("5-6",),
        grounding_parents=tuple(_elevator_grounding()),
    )
    generated = GeneratedPatterResult(
        grounded=True,
        provenance="generated",
        disclaimer=AI_PATTER_DISCLAIMER,
        exercise="Elevator",
        lines=(
            PatterLine(
                text="Look ahead at the horizon.",
                citations=(Citation(source="trainer", unit="5", page=5),),
            ),
        ),
        citations=(Citation(source="trainer", unit="5", page=5),),
    )

    malformed = judge_held_out_patter(case, generated, _RawCompleter("not json"))
    assert malformed.overall_pass is False
    assert malformed.coverage == 0
    assert malformed.pedagogy_order == 0
    assert malformed.style_match == 0
    assert malformed.factual_grounding == 0
    assert malformed.rationale

    out_of_range = judge_held_out_patter(
        case,
        generated,
        _FixedCompleter(
            {
                "coverage": 6,
                "pedagogy_order": 4,
                "style_match": 4,
                "factual_grounding": 5,
                "overall_pass": True,
                "rationale": "Score out of 1-5 range.",
            }
        ),
    )
    assert out_of_range.overall_pass is False
    assert out_of_range.coverage == 0

    bool_score = judge_held_out_patter(
        case,
        generated,
        _FixedCompleter(
            {
                "coverage": True,
                "pedagogy_order": 4,
                "style_match": 4,
                "factual_grounding": 5,
                "overall_pass": True,
                "rationale": "Boolean is not an int rubric score.",
            }
        ),
    )
    assert bool_score.overall_pass is False
    assert bool_score.coverage == 0


def test_judge_held_out_patter_fails_closed_on_ungrounded_result_without_calling_completer():
    case = HeldOutPatterCase(
        source="trainer",
        unit="5",
        exercise_heading="Elevator",
        reference_patter="SEE the nose go down.",
        reference_pages=("5-6",),
        grounding_parents=tuple(_elevator_grounding()),
    )
    ungrounded = GeneratedPatterResult(
        grounded=False,
        provenance="generated",
        disclaimer=AI_PATTER_DISCLAIMER,
        exercise="Elevator",
        lines=(),
        citations=(),
    )

    verdict = judge_held_out_patter(case, ungrounded, _UnusedCompleter())

    assert verdict.overall_pass is False
    assert verdict.coverage == 0
    assert verdict.factual_grounding == 0


class _FakeQueryEmbedder:
    def embed_query(self, text: str) -> list[float]:
        del text
        return [0.1, 0.2, 0.3]


class _RetrievingFakeCollection:
    def __init__(
        self,
        *,
        child_hits: list[dict],
        parents: dict[str, dict],
    ) -> None:
        self.child_hits = child_hits
        self.parents = parents
        self.last_pipeline: list = []

    def aggregate(self, pipeline: Sequence):
        self.last_pipeline = list(pipeline)
        return list(self.child_hits)

    def find(self, filter: dict, projection: dict | None = None):
        del projection
        for parent_id in filter.get("_id", {}).get("$in", []):
            doc = self.parents.get(parent_id)
            if doc is not None:
                yield dict(doc)


class _UnusedCompleter:
    def complete(self, system: str, user: str) -> str:
        raise AssertionError("completer must not be called")


class _RawCompleter:
    def __init__(self, text: str) -> None:
        self.text = text
        self.last_system = ""
        self.last_user = ""

    def complete(self, system: str, user: str) -> str:
        self.last_system = system
        self.last_user = user
        return self.text


class _FixedCompleter:
    def __init__(self, payload: dict) -> None:
        self.payload = payload
        self.last_system = ""
        self.last_user = ""

    def complete(self, system: str, user: str) -> str:
        self.last_system = system
        self.last_user = user
        return json.dumps(self.payload)
