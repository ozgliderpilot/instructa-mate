"""Static Unit Guide generator: verified Markdown -> cited HTML/Markdown guide.

Assembles a pre-flight instructor Unit Guide deterministically from the
committed Markdown intermediate via :func:`instructamate.stage2_chunker.chunk_unit_markdown`
(ADR 0002 — never touches PDFs).

Provenance safety (ADR 0001):
- **Reference Patter** (verbatim from the GFA Trainer Guide) and
  **Generated Patter** (AI-drafted via an optional :class:`PatterProvider`)
  are kept structurally and visually unmistakable in both the data model
  and every rendered output.
- Exercises without Reference Patter and without a ``PatterProvider`` render an
  explicit ``"No GFA Reference Patter in manual"`` note — patter is never
  fabricated.
"""
from __future__ import annotations

import html
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Protocol, Sequence

from instructamate.stage2_chunker import ChunkRecord, chunk_unit_markdown
from instructamate.stage4_patter import (
    AI_PATTER_DISCLAIMER,
    GeneratedPatterResult,
    PatterLine,
)
from instructamate.stage4_qa import Citation, page_from_token

__all__ = [
    "DEFAULT_GENERATED_PATTER_DISCLAIMER",
    "ExerciseItem",
    "FlightExercisesSection",
    "GENERATED_PATTER_BADGE",
    "GuideEntry",
    "GuideSection",
    "NO_PATTER_NOTE",
    "PatterBlock",
    "PatterLine",
    "PatterProvider",
    "REFERENCE_PATTER_BADGE",
    "UnitGuide",
    "build_unit_guide",
    "format_citation",
    "format_citations",
    "patter_block_from_generated",
    "render_unit_guide_html",
    "render_unit_guide_markdown",
]

REFERENCE_PATTER_BADGE = "GFA Reference Patter — Verbatim"
GENERATED_PATTER_BADGE = "AI-Drafted Generated Patter — Instructor Review Required"
NO_PATTER_NOTE = "No GFA Reference Patter in manual"
DEFAULT_GENERATED_PATTER_DISCLAIMER = AI_PATTER_DISCLAIMER

_NUMBERED_LINE = re.compile(r"^\d+\.\s+(?P<body>.+)$")
_DASH_LINE = re.compile(r"^(?P<indent>\s*)-\s+(?P<body>.+)$")
_NON_MANOEUVRE_HEADINGS = frozenset({"note", "notes"})


def _dedupe_citations(citations: Sequence[Citation]) -> tuple[Citation, ...]:
    seen: set[tuple[str, str, int]] = set()
    ordered: list[Citation] = []
    for citation in citations:
        key = (citation.source, citation.unit, citation.page)
        if key not in seen:
            seen.add(key)
            ordered.append(citation)
    return tuple(ordered)


def format_citation(citation: Citation) -> str:
    """Format a single citation as ``(Trainer, Unit 5, p.5)``."""
    return f"({citation.source.capitalize()}, Unit {citation.unit}, p.{citation.page})"


def format_citations(citations: Sequence[Citation]) -> str:
    """Format one or more citations compactly, grouping consecutive pages per (source, unit).

    Examples:
    - single page: ``(Trainer, Unit 5, p.7)``
    - consecutive pages: ``(Trainer, Unit 5, p.5–p.6)``
    - non-consecutive pages: ``(Trainer, Unit 5, p.5, p.7)``
    - multiple sources: ``(Trainer, Unit 5, p.5); (Pilot, Unit 5, p.4)``
    """
    unique = _dedupe_citations(citations)
    if not unique:
        return ""

    grouped: dict[tuple[str, str], list[int]] = {}
    for c in unique:
        grouped.setdefault((c.source, c.unit), []).append(c.page)

    parts: list[str] = []
    for (source, unit), pages in grouped.items():
        sorted_pages = sorted(set(pages))
        runs: list[str] = []
        start = prev = sorted_pages[0]
        for page in sorted_pages[1:]:
            if page == prev + 1:
                prev = page
            else:
                runs.append(f"p.{start}" if start == prev else f"p.{start}–p.{prev}")
                start = prev = page
        runs.append(f"p.{start}" if start == prev else f"p.{start}–p.{prev}")
        parts.append(f"({source.capitalize()}, Unit {unit}, {', '.join(runs)})")
    return "; ".join(parts)


@dataclass(frozen=True)
class PatterBlock:
    """Patter attached to an exercise, strictly tagged with provenance (ADR 0001).

    For ``provenance == "generated"``, ADR 0001 requires claim-level grounding:
    ``lines`` must be non-empty :class:`PatterLine` items, every line must carry
    non-empty text and at least one :class:`Citation`, and bare string lines are
    rejected.
    """

    provenance: Literal["reference", "generated"]
    text: str = ""
    lines: tuple[PatterLine, ...] = ()
    citations: tuple[Citation, ...] = ()
    disclaimer: str | None = None
    heading: str = ""

    def __post_init__(self) -> None:
        if self.provenance not in ("reference", "generated"):
            raise ValueError(f"invalid patter provenance: {self.provenance!r}")

        if not self.heading.strip():
            default_heading = (
                "Suggested Patter"
                if self.provenance == "reference"
                else "Generated Patter"
            )
            object.__setattr__(self, "heading", default_heading)

        normalized_lines: list[PatterLine] = []
        for item in self.lines:
            if isinstance(item, PatterLine):
                normalized_lines.append(
                    PatterLine(
                        text=item.text,
                        citations=_dedupe_citations(item.citations),
                    )
                )
            else:
                raise TypeError(
                    f"patter lines must be PatterLine instances, got {type(item).__name__}"
                )
        lines_tuple = tuple(normalized_lines)
        object.__setattr__(self, "lines", lines_tuple)

        all_citations = list(self.citations)
        for line in lines_tuple:
            all_citations.extend(line.citations)
        deduped_citations = _dedupe_citations(all_citations)
        object.__setattr__(self, "citations", deduped_citations)

        if not self.text and lines_tuple:
            object.__setattr__(
                self, "text", "\n".join(line.text for line in lines_tuple)
            )

        if self.provenance == "generated":
            if not lines_tuple:
                raise ValueError(
                    "generated PatterBlock requires at least one cited PatterLine"
                )
            for idx, line in enumerate(lines_tuple):
                if not line.text.strip():
                    raise ValueError(
                        f"generated PatterLine at index {idx} must have non-empty text"
                    )
                if not line.citations:
                    raise ValueError(
                        f"generated PatterLine at index {idx} must carry at least one citation"
                    )
            if not deduped_citations:
                raise ValueError("generated PatterBlock must carry citations")
            if not self.disclaimer or not self.disclaimer.strip():
                object.__setattr__(
                    self, "disclaimer", DEFAULT_GENERATED_PATTER_DISCLAIMER
                )


def patter_block_from_generated(
    result: GeneratedPatterResult,
) -> PatterBlock | None:
    """Adapt a :class:`GeneratedPatterResult` into a validated :class:`PatterBlock`.

    Returns ``None`` when ``result`` is ungrounded or empty (fail-closed).
    """
    if not result.grounded or not result.lines:
        return None
    return PatterBlock(
        provenance="generated",
        lines=result.lines,
        citations=result.citations,
        disclaimer=result.disclaimer,
    )


class PatterProvider(Protocol):
    """Pluggable provider for Generated Patter when a sub-exercise lacks Reference Patter."""

    def __call__(
        self,
        exercise_heading: str,
        exercise_chunks: Sequence[ChunkRecord],
    ) -> PatterBlock | None:
        """Return a ``provenance="generated"`` PatterBlock grounded in ``exercise_chunks``, or ``None``."""


@dataclass(frozen=True)
class GuideEntry:
    """One leaf section or subsection with verbatim text and exact citations."""

    id: str
    heading: str
    heading_path: tuple[str, ...]
    content_type: str
    text: str
    citations: tuple[Citation, ...]
    patter: PatterBlock | None = None


@dataclass(frozen=True)
class GuideSection:
    """One logical top-level section of a Unit Guide."""

    key: str
    title: str
    role: Literal["primary", "secondary"]
    entries: tuple[GuideEntry, ...]

    @property
    def citations(self) -> tuple[Citation, ...]:
        collected: list[Citation] = []
        for entry in self.entries:
            collected.extend(entry.citations)
            if entry.patter is not None:
                collected.extend(entry.patter.citations)
        return _dedupe_citations(collected)


@dataclass(frozen=True)
class ExerciseItem:
    """One flight sub-exercise (``###``) with verbatim body, citations, and optional patter."""

    id: str
    heading: str
    heading_path: tuple[str, ...]
    text: str
    citations: tuple[Citation, ...]
    patter: PatterBlock | None = None


@dataclass(frozen=True)
class FlightExercisesSection:
    """Flight Exercises section: optional preamble plus ordered sub-exercises."""

    title: str
    preamble: GuideEntry | None
    exercises: tuple[ExerciseItem, ...]
    key: str = "flight_exercises"
    role: Literal["primary", "secondary"] = "primary"

    @property
    def citations(self) -> tuple[Citation, ...]:
        collected: list[Citation] = []
        if self.preamble is not None:
            collected.extend(self.preamble.citations)
            if self.preamble.patter is not None:
                collected.extend(self.preamble.patter.citations)
        for ex in self.exercises:
            collected.extend(ex.citations)
            if ex.patter is not None:
                collected.extend(ex.patter.citations)
        return _dedupe_citations(collected)


@dataclass(frozen=True)
class UnitGuide:
    """Fully-cited, provenance-safe Unit Guide assembled from verified Markdown."""

    source: str
    unit: str
    unit_name: str
    revision: str
    aim_and_context: GuideSection | None
    key_messages: GuideSection | None
    competency_standards: GuideSection | None
    briefing: GuideSection | None
    flight_exercises: FlightExercisesSection | None
    common_problems: GuideSection | None
    airmanship: GuideSection | None
    pilot_reference: GuideSection | None = None

    @property
    def all_sections(self) -> tuple[GuideSection | FlightExercisesSection, ...]:
        ordered: list[GuideSection | FlightExercisesSection] = []
        for section in (
            self.aim_and_context,
            self.key_messages,
            self.competency_standards,
            self.briefing,
            self.flight_exercises,
            self.common_problems,
            self.airmanship,
            self.pilot_reference,
        ):
            if section is not None:
                ordered.append(section)
        return tuple(ordered)

    @property
    def all_citations(self) -> tuple[Citation, ...]:
        collected: list[Citation] = []
        for section in self.all_sections:
            collected.extend(section.citations)
        return _dedupe_citations(collected)


def _citations_from_record(record: ChunkRecord) -> tuple[Citation, ...]:
    citations: list[Citation] = []
    for token in record.pages:
        page = page_from_token(token, record.unit)
        if page is not None:
            citations.append(Citation(source=record.source, unit=record.unit, page=page))
    return _dedupe_citations(citations)


def _make_reference_patter(record: ChunkRecord) -> PatterBlock:
    return PatterBlock(
        provenance="reference",
        text=record.text,
        citations=_citations_from_record(record),
        heading=record.heading_path[-1] if record.heading_path else "Suggested Patter",
    )


def _make_reference_patter_group(records: Sequence[ChunkRecord]) -> PatterBlock:
    if len(records) == 1:
        return _make_reference_patter(records[0])
    combined_text = "\n\n".join(record.text for record in records if record.text)
    combined_citations: list[Citation] = []
    for record in records:
        combined_citations.extend(_citations_from_record(record))
    heading = records[0].heading_path[-1] if records[0].heading_path else "Suggested Patter"
    return PatterBlock(
        provenance="reference",
        text=combined_text,
        citations=_dedupe_citations(combined_citations),
        heading=heading,
    )


def _index_reference_patter(
    parents: Sequence[ChunkRecord],
) -> tuple[dict[str, list[ChunkRecord]], list[ChunkRecord]]:
    """Map each enclosing parent ID to all child ``reference_patter`` parent records."""
    non_patter_ids = {r.id for r in parents if r.content_type != "reference_patter"}
    by_parent_id: dict[str, list[ChunkRecord]] = {}
    orphan_patter: list[ChunkRecord] = []

    for record in parents:
        if record.content_type != "reference_patter":
            continue
        matched_parent: str | None = None
        for candidate_id in non_patter_ids:
            if record.id.startswith(f"{candidate_id}:"):
                if matched_parent is None or len(candidate_id) > len(matched_parent):
                    matched_parent = candidate_id
        if matched_parent is not None:
            by_parent_id.setdefault(matched_parent, []).append(record)
        else:
            orphan_patter.append(record)
    return by_parent_id, orphan_patter


def _entry_from_parent(
    record: ChunkRecord,
    patter: PatterBlock | None = None,
) -> GuideEntry:
    heading = record.heading_path[-1] if record.heading_path else record.id
    return GuideEntry(
        id=record.id,
        heading=heading,
        heading_path=tuple(record.heading_path),
        content_type=record.content_type,
        text=record.text,
        citations=_citations_from_record(record),
        patter=patter,
    )


def _section_or_none(
    key: str,
    title: str,
    role: Literal["primary", "secondary"],
    entries: Sequence[GuideEntry],
) -> GuideSection | None:
    if not entries:
        return None
    return GuideSection(key=key, title=title, role=role, entries=tuple(entries))


def _build_pilot_reference(
    pilot_md_path: Path,
    *,
    expected_unit: str,
) -> GuideSection | None:
    pilot_text = pilot_md_path.read_text(encoding="utf-8")
    pilot_records = chunk_unit_markdown(pilot_text)
    pilot_parents = [r for r in pilot_records if r.kind == "parent"]
    if not pilot_parents:
        return None
    pilot_first = pilot_parents[0]
    if pilot_first.source != "pilot":
        raise ValueError(
            f"pilot_md_path must have source='pilot', got {pilot_first.source!r}: {pilot_md_path}"
        )
    if pilot_first.unit != expected_unit:
        raise ValueError(
            f"pilot_md_path unit {pilot_first.unit!r} does not match trainer unit "
            f"{expected_unit!r}: {pilot_md_path}"
        )

    selected = [
        _entry_from_parent(r)
        for r in pilot_parents
        if r.content_type in ("key_messages", "self_check")
    ]
    return _section_or_none(
        key="pilot_reference",
        title="Pilot Guide Cross-Reference",
        role="secondary",
        entries=selected,
    )


def build_unit_guide(
    trainer_md_path: Path | str,
    *,
    pilot_md_path: Path | str | None = None,
    patter_provider: PatterProvider | None = None,
) -> UnitGuide:
    """Build a deterministic, fully-cited :class:`UnitGuide` from verified Markdown.

    Uses :func:`instructamate.stage2_chunker.chunk_unit_markdown` (ADR 0002 —
    never touches PDFs). If ``patter_provider`` is supplied, it is invoked only
    for flight sub-exercises that lack GFA Reference Patter, and any returned
    :class:`PatterBlock` must carry ``provenance == "generated"`` (ADR 0001).
    """
    trainer_path = Path(trainer_md_path)
    md_text = trainer_path.read_text(encoding="utf-8")
    records = chunk_unit_markdown(md_text)
    parents = [r for r in records if r.kind == "parent"]
    if not parents:
        raise ValueError(f"no chunk records produced from {trainer_path}")

    children_by_parent: dict[str, list[ChunkRecord]] = {}
    for record in records:
        if record.kind == "child" and record.parent_id is not None:
            children_by_parent.setdefault(record.parent_id, []).append(record)

    patter_by_parent, orphan_patter = _index_reference_patter(parents)

    first = parents[0]
    aim_context_entries: list[GuideEntry] = []
    key_message_entries: list[GuideEntry] = []
    competency_entries: list[GuideEntry] = []
    briefing_entries: list[GuideEntry] = []
    common_problem_entries: list[GuideEntry] = []
    airmanship_entries: list[GuideEntry] = []

    exercise_preamble: GuideEntry | None = None
    exercise_items: list[ExerciseItem] = []

    for parent in parents:
        ct = parent.content_type
        if ct == "reference_patter":
            continue

        attached_ref_records = patter_by_parent.get(parent.id)
        attached_ref = (
            _make_reference_patter_group(attached_ref_records)
            if attached_ref_records
            else None
        )

        if ct in ("aim", "admin", "self_check"):
            aim_context_entries.append(_entry_from_parent(parent, patter=attached_ref))
        elif ct == "key_messages":
            key_message_entries.append(_entry_from_parent(parent, patter=attached_ref))
        elif ct == "competency":
            competency_entries.append(_entry_from_parent(parent, patter=attached_ref))
        elif ct in ("briefing", "theory"):
            briefing_entries.append(_entry_from_parent(parent, patter=attached_ref))
        elif ct == "common_problems":
            common_problem_entries.append(_entry_from_parent(parent, patter=attached_ref))
        elif ct == "airmanship":
            airmanship_entries.append(_entry_from_parent(parent, patter=attached_ref))
        elif ct == "exercise":
            if len(parent.heading_path) <= 1 and exercise_preamble is None:
                exercise_preamble = _entry_from_parent(parent, patter=attached_ref)
                continue

            heading = parent.heading_path[-1] if parent.heading_path else parent.id
            patter_block: PatterBlock | None = attached_ref
            is_note_heading = heading.strip().rstrip(":").lower() in _NON_MANOEUVRE_HEADINGS

            if patter_block is None and patter_provider is not None and not is_note_heading:
                ex_chunks = tuple([parent, *children_by_parent.get(parent.id, [])])
                provided = patter_provider(heading, ex_chunks)
                if provided is not None:
                    if provided.provenance != "generated":
                        raise ValueError(
                            f"patter_provider must return provenance='generated', "
                            f"got {provided.provenance!r} for {heading!r}"
                        )
                    patter_block = provided

            exercise_items.append(
                ExerciseItem(
                    id=parent.id,
                    heading=heading,
                    heading_path=tuple(parent.heading_path),
                    text=parent.text,
                    citations=_citations_from_record(parent),
                    patter=patter_block,
                )
            )
        else:
            raise ValueError(f"unsupported content_type in unit guide: {ct!r}")

    # Preserve any orphan reference_patter (e.g. under a container exercise heading
    # with no direct body text of its own) so verbatim GFA patter is never dropped.
    for orphan in orphan_patter:
        heading = (
            orphan.heading_path[-2]
            if len(orphan.heading_path) >= 2
            else orphan.heading_path[-1]
        )
        exercise_items.append(
            ExerciseItem(
                id=orphan.id,
                heading=heading,
                heading_path=tuple(orphan.heading_path[:-1] or orphan.heading_path),
                text="",
                citations=_citations_from_record(orphan),
                patter=_make_reference_patter(orphan),
            )
        )

    flight_exercises: FlightExercisesSection | None = None
    if exercise_preamble is not None or exercise_items:
        flight_exercises = FlightExercisesSection(
            title="Flight Exercises",
            preamble=exercise_preamble,
            exercises=tuple(exercise_items),
        )

    pilot_section: GuideSection | None = None
    if pilot_md_path is not None:
        pilot_section = _build_pilot_reference(
            Path(pilot_md_path), expected_unit=first.unit
        )

    return UnitGuide(
        source=first.source,
        unit=first.unit,
        unit_name=first.unit_name,
        revision=first.revision,
        aim_and_context=_section_or_none(
            "aim_and_context", "Aim & Unit Context", "secondary", aim_context_entries
        ),
        key_messages=_section_or_none(
            "key_messages", "Key Messages", "primary", key_message_entries
        ),
        competency_standards=_section_or_none(
            "competency_standards",
            "Competency Standards",
            "secondary",
            competency_entries,
        ),
        briefing=_section_or_none(
            "briefing",
            "Lesson Planning & Pre-Flight Briefing",
            "primary",
            briefing_entries,
        ),
        flight_exercises=flight_exercises,
        common_problems=_section_or_none(
            "common_problems", "Common Problems", "primary", common_problem_entries
        ),
        airmanship=_section_or_none(
            "airmanship",
            "Threat & Error Management (Airmanship)",
            "primary",
            airmanship_entries,
        ),
        pilot_reference=pilot_section,
    )


# ---------------------------------------------------------------------------
# HTML rendering (self-contained, print-friendly, strictly escaped)
# ---------------------------------------------------------------------------

_HTML_CSS = """\
:root {
  --ink: #0f172a;
  --muted: #475569;
  --surface: #ffffff;
  --surface-subtle: #f8fafc;
  --border: #cbd5e1;
  --accent: #0f4c81;
  --ref-border: #166534;
  --ref-bg: #f0fdf4;
  --ref-badge-bg: #166534;
  --ref-badge-fg: #ffffff;
  --gen-border: #b45309;
  --gen-bg: #fffbeb;
  --gen-badge-bg: #b45309;
  --gen-badge-fg: #ffffff;
  --sec-border: #64748b;
  --sec-bg: #f1f5f9;
}
* { box-sizing: border-box; }
body {
  margin: 0;
  padding: 2rem 1.25rem;
  font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
  line-height: 1.55;
  color: var(--ink);
  background: #f1f5f9;
}
.guide {
  max-width: 920px;
  margin: 0 auto;
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: 10px;
  padding: 2rem 2.25rem;
  box-shadow: 0 2px 12px rgba(15, 23, 42, 0.06);
}
.guide-header {
  border-bottom: 3px solid var(--accent);
  padding-bottom: 1.1rem;
  margin-bottom: 1.5rem;
}
.guide-kicker {
  font-size: 0.8rem;
  font-weight: 700;
  letter-spacing: 0.08em;
  text-transform: uppercase;
  color: var(--accent);
  margin: 0 0 0.25rem;
}
.guide-header h1 {
  margin: 0 0 0.5rem;
  font-size: 1.85rem;
  line-height: 1.2;
}
.guide-meta {
  display: flex;
  flex-wrap: wrap;
  gap: 0.75rem 1.25rem;
  font-size: 0.9rem;
  color: var(--muted);
}
.provenance-legend {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(260px, 1fr));
  gap: 0.75rem;
  margin: 1rem 0 1.75rem;
}
.legend-item {
  padding: 0.65rem 0.85rem;
  border-radius: 6px;
  font-size: 0.85rem;
}
.legend-reference {
  background: var(--ref-bg);
  border: 2px solid var(--ref-border);
}
.legend-generated {
  background: var(--gen-bg);
  border: 2px dashed var(--gen-border);
}
.guide-section {
  margin: 1.75rem 0;
  padding: 1.15rem 1.3rem;
  border: 1px solid var(--border);
  border-radius: 8px;
  background: var(--surface);
}
.guide-section.section-secondary {
  background: var(--surface-subtle);
  border-left: 5px solid var(--sec-border);
}
.section-header {
  display: flex;
  flex-wrap: wrap;
  align-items: baseline;
  justify-content: space-between;
  gap: 0.5rem;
  border-bottom: 1px solid var(--border);
  padding-bottom: 0.45rem;
  margin-bottom: 0.9rem;
}
.section-header h2 {
  margin: 0;
  font-size: 1.3rem;
  color: var(--accent);
}
.role-badge {
  display: inline-block;
  font-size: 0.74rem;
  font-weight: 700;
  text-transform: uppercase;
  letter-spacing: 0.05em;
  padding: 0.18rem 0.5rem;
  border-radius: 4px;
}
.role-primary {
  background: #e0f2fe;
  color: #075985;
}
.role-secondary {
  background: var(--sec-bg);
  color: #334155;
  border: 1px solid #94a3b8;
}
.entry-block {
  margin: 0.85rem 0;
}
.entry-header {
  display: flex;
  flex-wrap: wrap;
  align-items: baseline;
  justify-content: space-between;
  gap: 0.4rem;
  margin-bottom: 0.35rem;
}
.entry-header h3 {
  margin: 0;
  font-size: 1.05rem;
  color: var(--ink);
}
.entry-group-label {
  font-size: 0.78rem;
  font-weight: 600;
  text-transform: uppercase;
  letter-spacing: 0.04em;
  color: var(--muted);
  margin: 1rem 0 0.25rem;
}
.citation {
  font-size: 0.82rem;
  font-weight: 600;
  color: #1e3a8a;
  background: #eff6ff;
  border: 1px solid #bfdbfe;
  border-radius: 4px;
  padding: 0.1rem 0.4rem;
  white-space: nowrap;
}
.body-content p {
  margin: 0.45rem 0;
}
.body-content ul, .body-content ol {
  margin: 0.4rem 0 0.55rem;
  padding-left: 1.4rem;
}
.body-content li {
  margin: 0.25rem 0;
}
.exercise-card {
  margin: 1.1rem 0;
  padding: 1rem 1.15rem;
  border: 1px solid var(--border);
  border-radius: 8px;
  background: var(--surface);
}
.exercise-header {
  display: flex;
  flex-wrap: wrap;
  align-items: baseline;
  justify-content: space-between;
  gap: 0.5rem;
  margin-bottom: 0.5rem;
}
.exercise-header h3 {
  margin: 0;
  font-size: 1.12rem;
}
.patter-block {
  margin-top: 0.9rem;
  padding: 0.85rem 1rem;
  border-radius: 6px;
}
.patter-reference {
  background: var(--ref-bg);
  border: 2px solid var(--ref-border);
  border-left: 6px solid var(--ref-border);
}
.patter-generated {
  background: var(--gen-bg);
  border: 2px dashed var(--gen-border);
  border-left: 6px dashed var(--gen-border);
}
.patter-absent {
  margin-top: 0.75rem;
  padding: 0.5rem 0.8rem;
  border: 1px dotted #94a3b8;
  border-radius: 5px;
  background: #f8fafc;
  color: var(--muted);
  font-size: 0.88rem;
  font-style: italic;
}
.patter-header {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  justify-content: space-between;
  gap: 0.5rem;
  margin-bottom: 0.55rem;
}
.provenance-badge {
  display: inline-block;
  font-size: 0.78rem;
  font-weight: 700;
  letter-spacing: 0.03em;
  padding: 0.22rem 0.55rem;
  border-radius: 4px;
}
.badge-reference {
  background: var(--ref-badge-bg);
  color: var(--ref-badge-fg);
}
.badge-generated {
  background: var(--gen-badge-bg);
  color: var(--gen-badge-fg);
}
.patter-disclaimer {
  margin: 0 0 0.6rem;
  padding: 0.45rem 0.65rem;
  background: #fef3c7;
  border: 1px solid #f59e0b;
  border-radius: 4px;
  font-size: 0.85rem;
  color: #78350f;
}
.patter-lines {
  margin: 0.35rem 0 0;
  padding-left: 1.35rem;
}
.patter-lines li {
  margin: 0.3rem 0;
}
.guide-footer {
  margin-top: 2rem;
  padding-top: 0.9rem;
  border-top: 1px solid var(--border);
  font-size: 0.82rem;
  color: var(--muted);
}
@media print {
  body {
    background: #ffffff;
    padding: 0;
    font-size: 10.5pt;
  }
  .guide {
    max-width: none;
    border: none;
    box-shadow: none;
    padding: 0;
  }
  .exercise-card, .patter-block, .guide-section {
    break-inside: avoid;
    page-break-inside: avoid;
  }
  .patter-reference, .patter-generated, .provenance-badge, .citation, .role-badge {
    -webkit-print-color-adjust: exact;
    print-color-adjust: exact;
  }
}
"""


def _esc(text: str) -> str:
    return html.escape(text, quote=True)


def _render_body_html(text: str) -> str:
    """Render verbatim Markdown prose/bullet/numbered lists as escaped HTML."""
    if not text.strip():
        return ""

    out: list[str] = []
    para_lines: list[str] = []
    in_ul = False
    in_nested_ul = False
    in_ol = False

    def flush_para() -> None:
        nonlocal para_lines
        if para_lines:
            joined = " ".join(para_lines)
            out.append(f"<p>{_esc(joined)}</p>")
            para_lines = []

    def close_lists() -> None:
        nonlocal in_ul, in_nested_ul, in_ol
        if in_nested_ul:
            out.append("</ul></li>")
            in_nested_ul = False
        if in_ul:
            out.append("</ul>")
            in_ul = False
        if in_ol:
            out.append("</ol>")
            in_ol = False

    for raw_line in text.splitlines():
        stripped = raw_line.strip()
        if not stripped:
            flush_para()
            close_lists()
            continue

        dash = _DASH_LINE.match(raw_line)
        if dash is not None:
            flush_para()
            if in_ol:
                out.append("</ol>")
                in_ol = False
            indent = len(dash.group("indent"))
            item_html = _esc(dash.group("body"))
            if indent >= 2 and in_ul:
                if not in_nested_ul:
                    # Open nested <ul> inside the previous <li>
                    if out and out[-1].endswith("</li>"):
                        out[-1] = out[-1][:-5]
                    else:
                        out.append("<li>")
                    out.append("<ul>")
                    in_nested_ul = True
                out.append(f"<li>{item_html}</li>")
            else:
                if in_nested_ul:
                    out.append("</ul></li>")
                    in_nested_ul = False
                if not in_ul:
                    out.append("<ul>")
                    in_ul = True
                out.append(f"<li>{item_html}</li>")
            continue

        num = _NUMBERED_LINE.match(stripped)
        if num is not None:
            flush_para()
            if in_nested_ul:
                out.append("</ul></li>")
                in_nested_ul = False
            if in_ul:
                out.append("</ul>")
                in_ul = False
            if not in_ol:
                out.append("<ol>")
                in_ol = True
            out.append(f"<li>{_esc(num.group('body'))}</li>")
            continue

        close_lists()
        para_lines.append(stripped)

    flush_para()
    close_lists()
    return "\n".join(out)


def _render_citation_span(citations: Sequence[Citation]) -> str:
    formatted = format_citations(citations)
    if not formatted:
        return ""
    return f'<span class="citation">{_esc(formatted)}</span>'


def _render_patter_html(patter: PatterBlock | None) -> str:
    if patter is None:
        return (
            '<div class="patter-absent" data-provenance="none">'
            f"{_esc(NO_PATTER_NOTE)}"
            "</div>"
        )

    if patter.provenance == "reference":
        cite_html = _render_citation_span(patter.citations)
        body_html = _render_body_html(patter.text)
        return (
            '<div class="patter-block patter-reference" data-provenance="reference">'
            '<div class="patter-header">'
            f'<span class="provenance-badge badge-reference">{_esc(REFERENCE_PATTER_BADGE)}</span>'
            f"{cite_html}"
            "</div>"
            f'<div class="body-content">{body_html}</div>'
            "</div>"
        )

    # Generated Patter (ADR 0001)
    cite_html = _render_citation_span(patter.citations)
    disclaimer_text = patter.disclaimer or DEFAULT_GENERATED_PATTER_DISCLAIMER
    if patter.lines:
        line_items: list[str] = []
        for line in patter.lines:
            line_cite = _render_citation_span(line.citations)
            suffix = f" {line_cite}" if line_cite else ""
            line_items.append(f"<li>{_esc(line.text)}{suffix}</li>")
        content_html = f'<ul class="patter-lines">{"".join(line_items)}</ul>'
    else:
        content_html = f'<div class="body-content">{_render_body_html(patter.text)}</div>'

    return (
        '<div class="patter-block patter-generated" data-provenance="generated">'
        '<div class="patter-header">'
        f'<span class="provenance-badge badge-generated">{_esc(GENERATED_PATTER_BADGE)}</span>'
        f"{cite_html}"
        "</div>"
        f'<p class="patter-disclaimer">{_esc(disclaimer_text)}</p>'
        f"{content_html}"
        "</div>"
    )


def _render_guide_section_html(section: GuideSection) -> str:
    sec_class = (
        "guide-section section-secondary"
        if section.role == "secondary"
        else "guide-section section-primary"
    )
    role_label = "Secondary Context" if section.role == "secondary" else "Primary Teaching"
    role_class = "role-secondary" if section.role == "secondary" else "role-primary"

    parts = [
        f'<section class="{sec_class}" id="{_esc(section.key)}">',
        '<div class="section-header">',
        f"<h2>{_esc(section.title)}</h2>",
        f'<span class="role-badge {role_class}">{_esc(role_label)}</span>',
        "</div>",
    ]

    last_group: str | None = None
    for entry in section.entries:
        group = entry.heading_path[0] if len(entry.heading_path) > 1 else None
        if group is not None and group != last_group:
            parts.append(f'<div class="entry-group-label">{_esc(group)}</div>')
            last_group = group
        elif group is None:
            last_group = None

        parts.append('<div class="entry-block">')
        parts.append('<div class="entry-header">')
        parts.append(f"<h3>{_esc(entry.heading)}</h3>")
        parts.append(_render_citation_span(entry.citations))
        parts.append("</div>")
        parts.append(f'<div class="body-content">{_render_body_html(entry.text)}</div>')
        if entry.patter is not None:
            parts.append(_render_patter_html(entry.patter))
        parts.append("</div>")

    parts.append("</section>")
    return "\n".join(parts)


def _render_exercises_html(section: FlightExercisesSection) -> str:
    parts = [
        f'<section class="guide-section section-primary" id="{_esc(section.key)}">',
        '<div class="section-header">',
        f"<h2>{_esc(section.title)}</h2>",
        '<span class="role-badge role-primary">Primary Teaching</span>',
        "</div>",
    ]

    if section.preamble is not None:
        parts.append('<div class="entry-block">')
        parts.append('<div class="entry-header">')
        parts.append("<h3>General Exercise Advice</h3>")
        parts.append(_render_citation_span(section.preamble.citations))
        parts.append("</div>")
        parts.append(
            f'<div class="body-content">{_render_body_html(section.preamble.text)}</div>'
        )
        if section.preamble.patter is not None:
            parts.append(_render_patter_html(section.preamble.patter))
        parts.append("</div>")

    for exercise in section.exercises:
        parts.append('<article class="exercise-card">')
        parts.append('<div class="exercise-header">')
        parts.append(f"<h3>{_esc(exercise.heading)}</h3>")
        parts.append(_render_citation_span(exercise.citations))
        parts.append("</div>")
        if exercise.text:
            parts.append(
                f'<div class="body-content">{_render_body_html(exercise.text)}</div>'
            )
        parts.append(_render_patter_html(exercise.patter))
        parts.append("</article>")

    parts.append("</section>")
    return "\n".join(parts)


def _guide_has_generated_patter(guide: UnitGuide) -> bool:
    if guide.flight_exercises is not None:
        preamble = guide.flight_exercises.preamble
        if (
            preamble is not None
            and preamble.patter is not None
            and preamble.patter.provenance == "generated"
        ):
            return True
        if any(
            ex.patter is not None and ex.patter.provenance == "generated"
            for ex in guide.flight_exercises.exercises
        ):
            return True
    for section in guide.all_sections:
        if isinstance(section, GuideSection):
            if any(
                e.patter is not None and e.patter.provenance == "generated"
                for e in section.entries
            ):
                return True
    return False


def render_unit_guide_html(guide: UnitGuide) -> str:
    """Render a :class:`UnitGuide` as self-contained, print-friendly HTML5."""
    title = f"Unit {guide.unit} — {guide.unit_name} | InstructaMate Unit Guide"
    source_label = f"{guide.source.capitalize()} Guide"
    has_generated = _guide_has_generated_patter(guide)

    sections_html: list[str] = []
    for section in guide.all_sections:
        if isinstance(section, FlightExercisesSection):
            sections_html.append(_render_exercises_html(section))
        else:
            sections_html.append(_render_guide_section_html(section))

    legend_items = [
        '<div class="legend-item legend-reference">'
        f'<span class="provenance-badge badge-reference">{_esc(REFERENCE_PATTER_BADGE)}</span>'
        " — Verbatim from the GFA Trainer Guide, cited by Unit &amp; page."
        "</div>"
    ]
    if has_generated:
        legend_items.append(
            '<div class="legend-item legend-generated">'
            f'<span class="provenance-badge badge-generated">{_esc(GENERATED_PATTER_BADGE)}</span>'
            " — AI-drafted restyling grounded in the manual; instructor review required."
            "</div>"
        )

    return "\n".join(
        [
            "<!DOCTYPE html>",
            '<html lang="en">',
            "<head>",
            '<meta charset="utf-8">',
            '<meta name="viewport" content="width=device-width, initial-scale=1">',
            f"<title>{_esc(title)}</title>",
            f"<style>\n{_HTML_CSS}</style>",
            "</head>",
            "<body>",
            '<main class="guide">',
            '<header class="guide-header">',
            '<p class="guide-kicker">InstructaMate · Pre-Flight Unit Guide</p>',
            f"<h1>Unit {_esc(guide.unit)} — {_esc(guide.unit_name)}</h1>",
            '<div class="guide-meta">',
            f"<span><strong>Source:</strong> {_esc(source_label)}</span>",
            f"<span><strong>Unit:</strong> {_esc(guide.unit)}</span>",
            f"<span><strong>Revision:</strong> {_esc(guide.revision)}</span>",
            "</div>",
            "</header>",
            '<aside class="provenance-legend" aria-label="Patter provenance key">',
            *legend_items,
            "</aside>",
            *sections_html,
            '<footer class="guide-footer">',
            f"Assembled deterministically from verified GFA {_esc(source_label)} Markdown "
            f"(Unit {_esc(guide.unit)}, rev {_esc(guide.revision)}). "
            "Every passage is cited to its source Unit and page.",
            "</footer>",
            "</main>",
            "</body>",
            "</html>",
            "",
        ]
    )


# ---------------------------------------------------------------------------
# Markdown rendering (equivalent provenance badges & citations)
# ---------------------------------------------------------------------------


def _render_patter_markdown(patter: PatterBlock | None) -> list[str]:
    if patter is None:
        return [f"*{NO_PATTER_NOTE}.*"]

    if patter.provenance == "reference":
        cite = format_citations(patter.citations)
        header = f"#### [{REFERENCE_PATTER_BADGE}] {patter.heading}"
        if cite:
            header = f"{header} — {cite}"
        return [header, "", patter.text]

    # Generated Patter
    cite = format_citations(patter.citations)
    header = f"#### [{GENERATED_PATTER_BADGE}]"
    if cite:
        header = f"{header} — {cite}"
    disclaimer = patter.disclaimer or DEFAULT_GENERATED_PATTER_DISCLAIMER
    disclaimer_lines = disclaimer.splitlines() or [disclaimer]
    quoted_disclaimer = [f"> *Disclaimer: {disclaimer_lines[0]}*"]
    quoted_disclaimer.extend(f"> *{extra}*" for extra in disclaimer_lines[1:])
    lines = [header, "", *quoted_disclaimer, ""]
    if patter.lines:
        for line in patter.lines:
            line_cite = format_citations(line.citations)
            suffix = f" {line_cite}" if line_cite else ""
            lines.append(f"- {line.text}{suffix}")
    elif patter.text:
        lines.append(patter.text)
    return lines


def _render_guide_section_markdown(section: GuideSection) -> list[str]:
    role_tag = " *(Secondary Context)*" if section.role == "secondary" else ""
    lines = [f"## {section.title}{role_tag}", ""]

    for entry in section.entries:
        cite = format_citations(entry.citations)
        if len(entry.heading_path) > 1:
            heading_label = " — ".join(entry.heading_path)
        else:
            heading_label = entry.heading
        header = f"### {heading_label}"
        if cite:
            header = f"{header} {cite}"
        lines.append(header)
        lines.append("")
        lines.append(entry.text)
        lines.append("")
        if entry.patter is not None:
            lines.extend(_render_patter_markdown(entry.patter))
            lines.append("")
    return lines


def _render_exercises_markdown(section: FlightExercisesSection) -> list[str]:
    lines = [f"## {section.title}", ""]
    if section.preamble is not None:
        cite = format_citations(section.preamble.citations)
        header = "### General Exercise Advice"
        if cite:
            header = f"{header} {cite}"
        lines.extend([header, "", section.preamble.text, ""])
        if section.preamble.patter is not None:
            lines.extend(_render_patter_markdown(section.preamble.patter))
            lines.append("")

    for exercise in section.exercises:
        cite = format_citations(exercise.citations)
        header = f"### {exercise.heading}"
        if cite:
            header = f"{header} {cite}"
        lines.append(header)
        lines.append("")
        if exercise.text:
            lines.append(exercise.text)
            lines.append("")
        lines.extend(_render_patter_markdown(exercise.patter))
        lines.append("")
    return lines


def render_unit_guide_markdown(guide: UnitGuide) -> str:
    """Render a :class:`UnitGuide` as clean, fully-cited Markdown."""
    source_label = f"{guide.source.capitalize()} Guide"
    has_generated = _guide_has_generated_patter(guide)
    provenance_key = f"> **Provenance Key:** `{REFERENCE_PATTER_BADGE}` = verbatim GFA manual text."
    if has_generated:
        provenance_key = (
            f"> **Provenance Key:** `{REFERENCE_PATTER_BADGE}` = verbatim GFA manual text; "
            f"`{GENERATED_PATTER_BADGE}` = AI-drafted restyling requiring instructor review."
        )
    lines = [
        f"# Unit {guide.unit} — {guide.unit_name}",
        "",
        f"**Source:** {source_label} | **Unit:** {guide.unit} | **Revision:** {guide.revision}",
        "",
        provenance_key,
        "",
    ]

    for section in guide.all_sections:
        if isinstance(section, FlightExercisesSection):
            lines.extend(_render_exercises_markdown(section))
        else:
            lines.extend(_render_guide_section_markdown(section))

    return "\n".join(lines).rstrip() + "\n"
