"""Stage-4 Generated Patter: grounded restyling, claim verification, held-out eval.

Implements ADR 0001 (Option B — grounded restyling from the exercise and related
Units, introducing no new procedural or factual claims) and deferred grilling
items #4 and #6.

Public seams:

- :data:`GROUNDING_CONTENT_TYPES` — primary content types allowed for factual grounding
- :data:`AI_PATTER_DISCLAIMER` — canonical provenance disclaimer (never Reference Patter)
- :class:`PatterLine` / :class:`GeneratedPatterResult` — provenance-tagged output model
- :func:`generate_patter_from_parents` — generate grounded patter with claim-citation check
- :func:`generate_patter_for_exercise` — retrieve guide parents then generate patter
- :class:`HeldOutPatterCase` / :func:`extract_held_out_cases` — held-out eval dataset seam
- :class:`PatterEvalVerdict` / :func:`judge_held_out_patter` — 1–5 rubric LLM-as-judge
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, Sequence

from instructamate.stage2_chunker import ChunkRecord, chunk_unit_markdown
from instructamate.stage3_retrieve import (
    DEFAULT_N,
    DEFAULT_P,
    GUIDE_SOURCES,
    ParentHit,
    ParentReranker,
    QueryEmbedder,
    retrieve_parents,
)
from instructamate.stage4_qa import Citation, Completer, page_from_token

__all__ = [
    "AI_PATTER_DISCLAIMER",
    "GROUNDING_CONTENT_TYPES",
    "GeneratedPatterResult",
    "HeldOutPatterCase",
    "PatterEvalVerdict",
    "PatterLine",
    "extract_held_out_cases",
    "generate_patter_for_exercise",
    "generate_patter_from_parents",
    "judge_held_out_patter",
]

#: Content roles permitted as factual grounding for Generated Patter (ADR 0001 Option B).
#: Excludes ``reference_patter`` (style-only) and all secondary roles.
GROUNDING_CONTENT_TYPES: frozenset[str] = frozenset(
    {
        "exercise",
        "briefing",
        "theory",
        "key_messages",
        "common_problems",
        "airmanship",
    }
)

#: Canonical disclaimer attached to every Generated Patter result so it is never
#: confused with authoritative verbatim GFA Reference Patter.
AI_PATTER_DISCLAIMER = (
    "AI-generated patter suggestion (not authoritative GFA Reference Patter). "
    "Restyled solely from cited GFA guide content; instructor review required before use."
)

_PATTER_SYSTEM_PROMPT = """\
You are InstructaMate, drafting AI-generated spoken instructional patter for a
gliding instructor (grounded restyling per ADR 0001).

Strict grounding rules:
- Draw factual, procedural, and safety substance ONLY from the Grounding Parent
  Chunks provided in the user message.
- Introduce NO new procedural or factual claims (no invented speeds, heights,
  techniques, or aircraft-specific figures). Only phrasing and instructional
  sequencing are new.
- Style Exemplars (Reference Patter), when present, are STYLE ONLY (spoken
  cadence, tone, SEE/HEAR/FEEL cues). NEVER copy facts from Style Exemplars and
  NEVER cite Style Exemplars.
- Every spoken patter line MUST carry one or more citations to the Grounding
  Parent Chunks that support it.
- If the Grounding Parent Chunks do not provide enough substance to draft safe,
  grounded patter for the exercise, refuse.

Respond with a single JSON object and nothing else:
- Grounded: {"grounded": true, "lines": [{"text": "<spoken patter line>", \
"citations": [{"source": "<pilot|trainer|other>", "unit": "<unit id>", "page": <int>}]}]}
- Not grounded: {"grounded": false}

Citations must use source/unit/page values from the Grounding Parent Chunks only.
Page is the integer page within the unit (e.g. token "5-5" → page 5, or bare "3" → page 3).
"""

_JUDGE_SYSTEM_PROMPT = """\
You are an SME-calibrated evaluator scoring AI-generated gliding patter against a
held-out authoritative GFA Reference Patter and the exercise's grounding chunks.

Score each dimension on an integer 1–5 rubric scale:
- coverage (1–5): covers the key teaching points and cues in the Reference Patter.
- pedagogy_order (1–5): sound GFA instructional sequence (e.g. lookout, stable
  platform, demonstration, sensory cues, student practice/hand-over).
- style_match (1–5): concise spoken GFA patter style (direct to student,
  SEE/HEAR/FEEL cues rather than textbook prose).
- factual_grounding (1–5): every claim strictly supported by the grounding chunks
  with no invented or dangerous additions.

Set overall_pass to true if an instructor could brief/fly with this patter with
at most minor edits; false if wrong, dangerous, ungrounded, or missing critical steps.

Respond with a single JSON object and nothing else:
{"coverage": <1-5>, "pedagogy_order": <1-5>, "style_match": <1-5>, \
"factual_grounding": <1-5>, "overall_pass": <bool>, "rationale": "<short reason>"}
"""


@dataclass(frozen=True)
class PatterLine:
    """One spoken patter line/claim with the citations that support it."""

    text: str
    citations: tuple[Citation, ...]


@dataclass(frozen=True)
class GeneratedPatterResult:
    """Grounded AI-drafted patter or a fail-closed ungrounded result.

    ``provenance`` is always ``"generated"`` and ``disclaimer`` is always
    :data:`AI_PATTER_DISCLAIMER` so Generated Patter is never confusable with
    authoritative verbatim Reference Patter.
    """

    grounded: bool
    provenance: Literal["generated"]
    disclaimer: str
    exercise: str
    lines: tuple[PatterLine, ...]
    citations: tuple[Citation, ...]


@dataclass(frozen=True)
class HeldOutPatterCase:
    """Held-out Reference Patter evaluation case extracted from a unit Markdown."""

    source: str
    unit: str
    exercise_heading: str
    reference_patter: str
    reference_pages: tuple[str, ...]
    grounding_parents: tuple[ParentHit, ...]


@dataclass(frozen=True)
class PatterEvalVerdict:
    """Held-out patter evaluation verdict on a 1–5 rubric scale.

    Fail-closed verdicts (ungrounded input or unparseable/out-of-range judge
    output) set all numeric scores to ``0`` and ``overall_pass`` to ``False``.
    """

    coverage: int
    pedagogy_order: int
    style_match: int
    factual_grounding: int
    overall_pass: bool
    rationale: str


def generate_patter_from_parents(
    exercise: str,
    grounding_parents: Sequence[ParentHit],
    completer: Completer,
    *,
    style_exemplars: Sequence[ParentHit] = (),
) -> GeneratedPatterResult:
    """Generate grounded patter for ``exercise`` from ``grounding_parents``.

    Only parents whose ``content_type`` is in :data:`GROUNDING_CONTENT_TYPES` are
    admitted as factual grounding (``reference_patter`` and secondary roles are
    filtered out). Optional ``style_exemplars`` (``reference_patter`` chunks) are
    passed to the model labelled as style-only and are NEVER accepted as factual
    citation backing during post-generation verification.

    Fails closed (``grounded=False``, empty ``lines`` and ``citations``) on empty
    grounding chunks, malformed JSON, ``grounded: false``, any line missing valid
    citations, or any citation not backed by ``grounding_parents``.
    """
    if not exercise.strip():
        return _ungrounded(exercise)

    valid_grounding = [
        parent
        for parent in grounding_parents
        if parent.content_type in GROUNDING_CONTENT_TYPES
    ]
    if not valid_grounding:
        return _ungrounded(exercise)

    valid_exemplars = [
        parent
        for parent in style_exemplars
        if parent.content_type == "reference_patter"
    ]

    raw = completer.complete(
        _PATTER_SYSTEM_PROMPT,
        _patter_user_prompt(exercise, valid_grounding, valid_exemplars),
    )
    parsed = _parse_json_object(raw)
    if parsed is None or parsed.get("grounded") is not True:
        return _ungrounded(exercise)

    lines = _parse_patter_lines(parsed.get("lines"))
    if lines is None or not lines:
        return _ungrounded(exercise)

    allowed_keys = _allowed_citation_keys(valid_grounding)
    for line in lines:
        if not _citations_supported(line.citations, allowed_keys):
            return _ungrounded(exercise)

    top_citations = tuple(
        dict.fromkeys(citation for line in lines for citation in line.citations)
    )
    return GeneratedPatterResult(
        grounded=True,
        provenance="generated",
        disclaimer=AI_PATTER_DISCLAIMER,
        exercise=exercise,
        lines=lines,
        citations=top_citations,
    )


def generate_patter_for_exercise(
    exercise: str,
    collection: Any,
    embedder: QueryEmbedder,
    completer: Completer,
    *,
    n: int = DEFAULT_N,
    p: int = DEFAULT_P,
    fusion: Literal["vector", "hybrid"] = "hybrid",
    reranker: ParentReranker | None = None,
    sources: Sequence[str] = GUIDE_SOURCES,
    style_exemplars: Sequence[ParentHit] = (),
) -> GeneratedPatterResult:
    """Retrieve guide parents for ``exercise`` then generate grounded patter.

    Defaults ``sources`` to :data:`GUIDE_SOURCES` (Pilot + Trainer guides) per
    ADR 0001 Option B and filters retrieval strictly to
    :data:`GROUNDING_CONTENT_TYPES` at query time so ``reference_patter`` never
    consumes top-``p`` grounding slots or leaks the target exercise's own
    Reference Patter into generation. Pass explicit ``style_exemplars`` from
    other exercises when style guidance is desired.
    """
    if not exercise.strip():
        return _ungrounded(exercise)

    retrieved = retrieve_parents(
        exercise,
        collection,
        embedder,
        n=n,
        p=p,
        fusion=fusion,
        reranker=reranker,
        sources=sources,
        content_types=sorted(GROUNDING_CONTENT_TYPES),
    )
    grounding = [
        hit for hit in retrieved if hit.content_type in GROUNDING_CONTENT_TYPES
    ]
    return generate_patter_from_parents(
        exercise,
        grounding,
        completer,
        style_exemplars=style_exemplars,
    )


def extract_held_out_cases(
    md_path: Path | str,
    *,
    related_md_paths: Sequence[Path | str] = (),
) -> list[HeldOutPatterCase]:
    """Extract held-out Reference Patter eval cases from verified unit Markdown.

    Parses ``md_path`` (plus any optional ``related_md_paths`` for Option B
    cross-unit grounding, e.g. matching Pilot Guide or prerequisite units) via
    :func:`~instructamate.stage2_chunker.chunk_unit_markdown`, finds every
    parent chunk in ``md_path`` with ``content_type == "reference_patter"``,
    and pairs each with the grounding parent chunks (all ``reference_patter``
    and secondary chunks stripped).
    """
    md_text = Path(md_path).read_text(encoding="utf-8")
    records = chunk_unit_markdown(md_text)

    parent_records = [r for r in records if r.kind == "parent"]
    grounding_list = [
        _record_to_parent_hit(r)
        for r in parent_records
        if r.content_type in GROUNDING_CONTENT_TYPES
    ]
    for extra_path in related_md_paths:
        extra_records = chunk_unit_markdown(Path(extra_path).read_text(encoding="utf-8"))
        grounding_list.extend(
            _record_to_parent_hit(r)
            for r in extra_records
            if r.kind == "parent" and r.content_type in GROUNDING_CONTENT_TYPES
        )
    grounding_parents = tuple(grounding_list)

    cases: list[HeldOutPatterCase] = []
    for record in parent_records:
        if record.content_type != "reference_patter":
            continue
        cases.append(
            HeldOutPatterCase(
                source=record.source,
                unit=record.unit,
                exercise_heading=_exercise_heading_for(record),
                reference_patter=record.text,
                reference_pages=tuple(record.pages),
                grounding_parents=grounding_parents,
            )
        )
    return cases


def judge_held_out_patter(
    case: HeldOutPatterCase,
    generated: GeneratedPatterResult,
    completer: Completer,
    *,
    extra_grounding_parents: Sequence[ParentHit] = (),
) -> PatterEvalVerdict:
    """Score ``generated`` patter against a held-out Reference Patter ``case``.

    ``extra_grounding_parents`` lets callers supply Option B cross-unit parents
    that backed ``generated`` so valid cross-unit citations are visible to the
    judge. Fails closed (all scores ``0``, ``overall_pass=False``) when
    ``generated`` is ungrounded/empty or when the judge emits malformed or
    out-of-range JSON.
    """
    if not generated.grounded or not generated.lines:
        return _failed_verdict("generated patter is ungrounded or empty")

    raw = completer.complete(
        _JUDGE_SYSTEM_PROMPT,
        _judge_user_prompt(case, generated, extra_grounding_parents),
    )
    return _parse_eval_verdict(raw)


def _ungrounded(exercise: str) -> GeneratedPatterResult:
    return GeneratedPatterResult(
        grounded=False,
        provenance="generated",
        disclaimer=AI_PATTER_DISCLAIMER,
        exercise=exercise,
        lines=(),
        citations=(),
    )


def _failed_verdict(rationale: str) -> PatterEvalVerdict:
    return PatterEvalVerdict(
        coverage=0,
        pedagogy_order=0,
        style_match=0,
        factual_grounding=0,
        overall_pass=False,
        rationale=rationale,
    )


def _record_to_parent_hit(record: ChunkRecord) -> ParentHit:
    return ParentHit(
        id=record.id,
        source=record.source,
        unit=record.unit,
        pages=tuple(record.pages),
        heading_path=tuple(record.heading_path),
        text=record.text,
        content_type=record.content_type,
    )


def _exercise_heading_for(record: ChunkRecord) -> str:
    if len(record.heading_path) >= 2:
        return record.heading_path[-2]
    if record.heading_path:
        return record.heading_path[0]
    return record.id


def _patter_user_prompt(
    exercise: str,
    grounding_parents: Sequence[ParentHit],
    style_exemplars: Sequence[ParentHit],
) -> str:
    grounding_blocks = [
        _format_grounding_parent(i, parent)
        for i, parent in enumerate(grounding_parents, start=1)
    ]
    parts = [
        f"Exercise:\n{exercise}",
        "Grounding Parent Chunks (citable factual source — cite ONLY from these):\n"
        + "\n\n".join(grounding_blocks),
    ]
    if style_exemplars:
        exemplar_blocks = [
            _format_style_exemplar(i, exemplar)
            for i, exemplar in enumerate(style_exemplars, start=1)
        ]
        parts.append(
            "Style Exemplars — Reference Patter (STYLE ONLY: phrasing/cadence "
            "reference; DO NOT copy facts or cite these):\n"
            + "\n\n".join(exemplar_blocks)
        )
    return "\n\n".join(parts)


def _format_grounding_parent(index: int, parent: ParentHit) -> str:
    pages = ", ".join(parent.pages) if parent.pages else "(none)"
    heading = " > ".join(parent.heading_path) if parent.heading_path else "(none)"
    return (
        f"[{index}] id={parent.id}\n"
        f"source={parent.source} unit={parent.unit} pages=[{pages}]\n"
        f"heading={heading} content_type={parent.content_type}\n"
        f"{parent.text}"
    )


def _format_style_exemplar(index: int, exemplar: ParentHit) -> str:
    heading = " > ".join(exemplar.heading_path) if exemplar.heading_path else "(none)"
    return (
        f"[STYLE-{index}] (STYLE ONLY — DO NOT CITE)\n"
        f"heading={heading}\n"
        f"{exemplar.text}"
    )


def _judge_user_prompt(
    case: HeldOutPatterCase,
    generated: GeneratedPatterResult,
    extra_grounding_parents: Sequence[ParentHit] = (),
) -> str:
    ref_pages = ", ".join(case.reference_pages) if case.reference_pages else "(none)"
    generated_lines = "\n".join(
        f"- {line.text} [citations: "
        + ", ".join(f"{c.source} u{c.unit} p.{c.page}" for c in line.citations)
        + "]"
        for line in generated.lines
    )
    seen_ids: set[str] = set()
    all_grounding: list[ParentHit] = []
    for parent in (*case.grounding_parents, *extra_grounding_parents):
        if parent.content_type not in GROUNDING_CONTENT_TYPES:
            continue
        if parent.id in seen_ids:
            continue
        seen_ids.add(parent.id)
        all_grounding.append(parent)

    grounding_blocks = [
        _format_grounding_parent(i, parent)
        for i, parent in enumerate(all_grounding, start=1)
    ]
    grounding_text = "\n\n".join(grounding_blocks) if grounding_blocks else "(none)"
    return (
        f"Exercise: {case.exercise_heading} "
        f"(source={case.source}, unit={case.unit})\n\n"
        f"Held-out Reference Patter (pages=[{ref_pages}]):\n"
        f"{case.reference_patter}\n\n"
        f"Candidate Generated Patter:\n{generated_lines}\n\n"
        f"Grounding Parent Chunks:\n{grounding_text}"
    )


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


def _parse_citations(raw: Any) -> tuple[Citation, ...] | None:
    if not isinstance(raw, list) or not raw:
        return None
    citations: list[Citation] = []
    for item in raw:
        if not isinstance(item, dict):
            return None
        source = item.get("source")
        unit = item.get("unit")
        page = item.get("page")
        if not isinstance(source, str) or not source.strip():
            return None
        if isinstance(unit, bool) or not isinstance(unit, (str, int)):
            return None
        unit_str = str(unit).strip()
        if not unit_str:
            return None
        if isinstance(page, bool) or not isinstance(page, int) or page < 1:
            return None
        citations.append(Citation(source=source.strip(), unit=unit_str, page=page))
    return tuple(dict.fromkeys(citations))


def _parse_patter_lines(raw: Any) -> tuple[PatterLine, ...] | None:
    if not isinstance(raw, list) or not raw:
        return None
    parsed_lines: list[PatterLine] = []
    for item in raw:
        if not isinstance(item, dict):
            return None
        text = item.get("text")
        if not isinstance(text, str) or not text.strip():
            return None
        citations = _parse_citations(item.get("citations"))
        if citations is None or not citations:
            return None
        parsed_lines.append(PatterLine(text=text.strip(), citations=citations))
    return tuple(parsed_lines)


def _parse_eval_verdict(raw: str) -> PatterEvalVerdict:
    data = _parse_json_object(raw)
    if data is None:
        return _failed_verdict("unparseable judge output")

    scores: dict[str, int] = {}
    for field in ("coverage", "pedagogy_order", "style_match", "factual_grounding"):
        value = data.get(field)
        if isinstance(value, bool) or not isinstance(value, int) or not (1 <= value <= 5):
            return _failed_verdict(f"invalid rubric score for {field}")
        scores[field] = value

    overall_pass = data.get("overall_pass")
    if not isinstance(overall_pass, bool):
        return _failed_verdict("invalid judge overall_pass")

    rationale = data.get("rationale")
    if not isinstance(rationale, str):
        rationale = ""

    return PatterEvalVerdict(
        coverage=scores["coverage"],
        pedagogy_order=scores["pedagogy_order"],
        style_match=scores["style_match"],
        factual_grounding=scores["factual_grounding"],
        overall_pass=overall_pass,
        rationale=rationale.strip(),
    )


def _allowed_citation_keys(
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


def _citations_supported(
    citations: Sequence[Citation],
    allowed_keys: set[tuple[str, str, int]],
) -> bool:
    return all((c.source, c.unit, c.page) in allowed_keys for c in citations)
