"""Tests for the static Unit Guide generator and provenance-safe renderers."""
from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import Sequence

import pytest

from instructamate.stage2_chunker import ChunkRecord
from instructamate.stage4_qa import Citation
from instructamate.unit_guide import (
    DEFAULT_GENERATED_PATTER_DISCLAIMER,
    GENERATED_PATTER_BADGE,
    NO_PATTER_NOTE,
    REFERENCE_PATTER_BADGE,
    PatterBlock,
    PatterLine,
    build_unit_guide,
    format_citation,
    format_citations,
    render_unit_guide_html,
    render_unit_guide_markdown,
)

ROOT = Path(__file__).resolve().parent.parent
CORPUS_MD = ROOT / "corpus" / "md"
TRAINER_UNIT5 = CORPUS_MD / "trainer" / "unit-05.md"
PILOT_UNIT5 = CORPUS_MD / "pilot" / "unit-05.md"
TRAINER_UNIT13A = CORPUS_MD / "trainer" / "unit-13A.md"


def _exercise_by_heading(guide, heading: str):
    assert guide.flight_exercises is not None
    matches = [ex for ex in guide.flight_exercises.exercises if ex.heading == heading]
    assert len(matches) == 1, f"expected 1 exercise named {heading!r}, got {len(matches)}"
    return matches[0]


def _load_cli_module():
    script_path = ROOT / "scripts" / "build_unit_guide.py"
    spec = importlib.util.spec_from_file_location("build_unit_guide_cli", script_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# ---------------------------------------------------------------------------
# Unit 5 assembly & citation invariants
# ---------------------------------------------------------------------------


def test_build_unit5_guide_metadata_and_all_sections():
    guide = build_unit_guide(TRAINER_UNIT5, pilot_md_path=PILOT_UNIT5)

    assert guide.source == "trainer"
    assert guide.unit == "5"
    assert guide.unit_name == "Primary Effects of Controls"
    assert guide.revision == "1.0"

    # All major sections present in instructor briefing order.
    assert guide.aim_and_context is not None
    assert guide.aim_and_context.role == "secondary"
    assert guide.key_messages is not None
    assert guide.key_messages.role == "primary"
    assert guide.competency_standards is not None
    assert guide.competency_standards.role == "secondary"
    assert guide.briefing is not None
    assert guide.briefing.role == "primary"
    assert guide.flight_exercises is not None
    assert guide.flight_exercises.preamble is not None
    assert guide.common_problems is not None
    assert guide.airmanship is not None
    assert guide.pilot_reference is not None
    assert guide.pilot_reference.role == "secondary"

    # Every section carries valid, non-empty citations.
    for section in guide.all_sections:
        assert section.citations, f"section {section.title!r} has no citations"
        for c in section.citations:
            assert c.source in ("trainer", "pilot")
            assert c.unit == "5"
            assert c.page >= 1

    # Pilot cross-reference cites Pilot Guide Key Messages (p.2) and Self-Check (p.8).
    pilot_entries = {e.content_type: e for e in guide.pilot_reference.entries}
    assert "key_messages" in pilot_entries
    assert "self_check" in pilot_entries
    assert pilot_entries["key_messages"].citations == (Citation("pilot", "5", 2),)
    assert pilot_entries["self_check"].citations == (Citation("pilot", "5", 8),)


def test_unit5_reference_patter_verbatim_and_exact_page_citations():
    guide = build_unit_guide(TRAINER_UNIT5)

    elevator = _exercise_by_heading(guide, "Elevator")
    aileron = _exercise_by_heading(guide, "Aileron")
    rudder = _exercise_by_heading(guide, "Rudder")

    # Elevator: Reference Patter spans p.5–p.6 verbatim.
    assert elevator.patter is not None
    assert elevator.patter.provenance == "reference"
    assert elevator.patter.citations == (
        Citation("trainer", "5", 5),
        Citation("trainer", "5", 6),
    )
    assert "Look ahead at the horizon. This is the correct attitude for normal flight" in elevator.patter.text
    assert "SEE the position of the nose below the horizon" in elevator.patter.text
    assert "Now it’s your turn... (repeat)" in elevator.patter.text

    # Aileron: Reference Patter on p.7 verbatim.
    assert aileron.patter is not None
    assert aileron.patter.provenance == "reference"
    assert aileron.patter.citations == (Citation("trainer", "5", 7),)
    assert "Primary Effect of the Ailerons" in aileron.patter.text
    assert "SEE the wing go down as I move the stick to the right." in aileron.patter.text

    # Rudder: Reference Patter on p.9 verbatim.
    assert rudder.patter is not None
    assert rudder.patter.provenance == "reference"
    assert rudder.patter.citations == (Citation("trainer", "5", 9),)
    assert "Primary Effect of the Rudder" in rudder.patter.text
    assert "SEE the nose go to the right as I push the right pedal forward." in rudder.patter.text


def test_handover_exercise_has_no_patter_without_provider():
    guide = build_unit_guide(TRAINER_UNIT5)
    handover = _exercise_by_heading(guide, "Hand-over/take-over Procedure")

    assert handover.patter is None
    assert handover.citations == (Citation("trainer", "5", 5),)
    assert "your aircraft/my aircraft" in handover.text


def test_handover_exercise_receives_generated_patter_from_provider():
    called_with: list[tuple[str, tuple[ChunkRecord, ...]]] = []

    def fake_provider(
        exercise_heading: str,
        exercise_chunks: Sequence[ChunkRecord],
    ) -> PatterBlock | None:
        called_with.append((exercise_heading, tuple(exercise_chunks)))
        if exercise_heading != "Hand-over/take-over Procedure":
            return None
        return PatterBlock(
            provenance="generated",
            disclaimer="AI-drafted for instructor review — verify before briefing.",
            lines=(
                PatterLine(
                    text="Before handing over control, state clearly: 'Your aircraft.'",
                    citations=(Citation("trainer", "5", 5),),
                ),
                PatterLine(
                    text="Wait for the formal response: 'My aircraft.' Never vary this procedure.",
                    citations=(Citation("trainer", "5", 5),),
                ),
            ),
            citations=(Citation("trainer", "5", 5),),
        )

    guide = build_unit_guide(TRAINER_UNIT5, patter_provider=fake_provider)

    # Provider must NOT be called for exercises that already have GFA Reference Patter.
    called_headings = [h for h, _ in called_with]
    assert "Hand-over/take-over Procedure" in called_headings
    assert "Elevator" not in called_headings
    assert "Aileron" not in called_headings
    assert "Rudder" not in called_headings

    # Chunks passed to provider must belong to the exercise and contain no reference_patter.
    handover_chunks = dict(called_with)["Hand-over/take-over Procedure"]
    assert len(handover_chunks) >= 1
    assert handover_chunks[0].kind == "parent"
    assert all(c.content_type != "reference_patter" for c in handover_chunks)

    # Hand-over/take-over now has provenance="generated" patter; reference exercises stay "reference".
    handover = _exercise_by_heading(guide, "Hand-over/take-over Procedure")
    assert handover.patter is not None
    assert handover.patter.provenance == "generated"
    assert handover.patter.disclaimer == "AI-drafted for instructor review — verify before briefing."
    assert len(handover.patter.lines) == 2
    assert handover.patter.citations == (Citation("trainer", "5", 5),)

    assert _exercise_by_heading(guide, "Elevator").patter.provenance == "reference"
    assert _exercise_by_heading(guide, "Aileron").patter.provenance == "reference"
    assert _exercise_by_heading(guide, "Rudder").patter.provenance == "reference"


def test_patter_provider_cannot_spoof_reference_provenance():
    def bad_provider(
        exercise_heading: str,
        exercise_chunks: Sequence[ChunkRecord],
    ) -> PatterBlock | None:
        return PatterBlock(
            provenance="reference",
            text="Fabricated text posing as verbatim GFA patter.",
            citations=(Citation("trainer", "5", 5),),
        )

    with pytest.raises(ValueError, match="provenance='generated'"):
        build_unit_guide(TRAINER_UNIT5, patter_provider=bad_provider)


def test_generated_patter_always_has_default_disclaimer():
    block = PatterBlock(
        provenance="generated",
        lines=(PatterLine("Sample line.", (Citation("trainer", "5", 5),)),),
    )
    assert block.disclaimer == DEFAULT_GENERATED_PATTER_DISCLAIMER
    assert block.citations == (Citation("trainer", "5", 5),)


def test_unit13a_variant_unit_preserves_briefing_reference_patter():
    guide = build_unit_guide(TRAINER_UNIT13A)
    assert guide.unit == "13A"
    assert guide.briefing is not None
    patter_entries = [e for e in guide.briefing.entries if e.patter is not None]
    assert len(patter_entries) == 1
    assert patter_entries[0].patter.provenance == "reference"
    assert patter_entries[0].patter.citations == (Citation("trainer", "13A", 6),)


# ---------------------------------------------------------------------------
# Citation formatting helpers
# ---------------------------------------------------------------------------


def test_citation_formatting():
    assert format_citation(Citation("trainer", "5", 7)) == "(Trainer, Unit 5, p.7)"
    assert format_citations([Citation("trainer", "5", 5), Citation("trainer", "5", 6)]) == (
        "(Trainer, Unit 5, p.5–p.6)"
    )
    assert format_citations([Citation("trainer", "5", 5), Citation("trainer", "5", 8)]) == (
        "(Trainer, Unit 5, p.5, p.8)"
    )
    assert format_citations([Citation("trainer", "5", 5), Citation("pilot", "5", 2)]) == (
        "(Trainer, Unit 5, p.5); (Pilot, Unit 5, p.2)"
    )


# ---------------------------------------------------------------------------
# HTML and Markdown renderer provenance & escaping tests
# ---------------------------------------------------------------------------


def test_render_html_without_provider_has_reference_badges_and_zero_fabricated_patter():
    guide = build_unit_guide(TRAINER_UNIT5, pilot_md_path=PILOT_UNIT5)
    rendered = render_unit_guide_html(guide)

    assert rendered.startswith("<!DOCTYPE html>")
    assert "<style>" in rendered
    assert "@media print" in rendered
    # Self-contained: zero external CDN links.
    assert "http://" not in rendered
    assert "https://" not in rendered

    # Reference patter badge + distinct structural markup present.
    assert REFERENCE_PATTER_BADGE in rendered
    assert 'class="patter-block patter-reference" data-provenance="reference"' in rendered

    # Zero fabricated generated patter when no provider was given.
    assert GENERATED_PATTER_BADGE not in rendered
    assert 'data-provenance="generated"' not in rendered
    assert NO_PATTER_NOTE in rendered

    # Exact Trainer & Pilot citations rendered.
    assert "(Trainer, Unit 5, p.5–p.6)" in rendered
    assert "(Trainer, Unit 5, p.7)" in rendered
    assert "(Trainer, Unit 5, p.9)" in rendered
    assert "(Pilot, Unit 5, p.2)" in rendered
    assert "(Pilot, Unit 5, p.8)" in rendered


def test_render_html_with_generated_patter_distinguishes_provenance():
    def fake_provider(
        exercise_heading: str,
        exercise_chunks: Sequence[ChunkRecord],
    ) -> PatterBlock | None:
        if exercise_heading != "Hand-over/take-over Procedure":
            return None
        return PatterBlock(
            provenance="generated",
            disclaimer="Instructor review required prior to flight.",
            lines=(
                PatterLine("State 'Your aircraft' clearly.", (Citation("trainer", "5", 5),)),
                PatterLine("Wait for 'My aircraft' response.", (Citation("trainer", "5", 5),)),
            ),
        )

    guide = build_unit_guide(TRAINER_UNIT5, patter_provider=fake_provider)
    rendered = render_unit_guide_html(guide)

    assert REFERENCE_PATTER_BADGE in rendered
    assert GENERATED_PATTER_BADGE in rendered
    assert 'class="patter-block patter-reference" data-provenance="reference"' in rendered
    assert 'class="patter-block patter-generated" data-provenance="generated"' in rendered
    assert "Instructor review required prior to flight." in rendered
    assert "State &#x27;Your aircraft&#x27; clearly." in rendered
    assert "border: 2px solid var(--ref-border);" in rendered
    assert "border: 2px dashed var(--gen-border);" in rendered


def test_render_html_escapes_unsafe_markup(tmp_path: Path):
    synthetic_md = """\
---
source: trainer
unit: 99
unit_name: Test <script>alert("title")</script> & More
revision: "1.0"
---

# Unit 99 — Test

<!-- page: 99-1 -->

## FLIGHT EXERCISES
<!-- content_type: exercise -->

### Bank <img src=x onerror=alert(1)> & Pitch

- Maintain 50 < airspeed & airspeed < 70 knots.
- Watch out for <script>evil()</script> markers.
"""
    md_path = tmp_path / "unit-99.md"
    md_path.write_text(synthetic_md, encoding="utf-8")

    def xss_provider(heading: str, chunks: Sequence[ChunkRecord]) -> PatterBlock:
        return PatterBlock(
            provenance="generated",
            disclaimer="Check <script>disc()</script> & verify.",
            lines=(
                PatterLine(
                    "Hold <attitude> & say '<b>clear</b>'.",
                    (Citation("trainer", "99", 1),),
                ),
            ),
        )

    guide = build_unit_guide(md_path, patter_provider=xss_provider)
    rendered = render_unit_guide_html(guide)

    assert "<script>" not in rendered
    assert "<img " not in rendered
    assert "<b>clear</b>" not in rendered
    assert "&lt;script&gt;alert(&quot;title&quot;)&lt;/script&gt;" in rendered
    assert "50 &lt; airspeed &amp; airspeed &lt; 70 knots." in rendered
    assert "&lt;script&gt;evil()&lt;/script&gt;" in rendered
    assert "&lt;script&gt;disc()&lt;/script&gt;" in rendered
    assert "&lt;attitude&gt;" in rendered


def test_render_markdown_preserves_provenance_and_citations():
    guide_plain = build_unit_guide(TRAINER_UNIT5, pilot_md_path=PILOT_UNIT5)
    md_plain = render_unit_guide_markdown(guide_plain)

    assert "# Unit 5 — Primary Effects of Controls" in md_plain
    assert REFERENCE_PATTER_BADGE in md_plain
    assert GENERATED_PATTER_BADGE not in md_plain
    assert NO_PATTER_NOTE in md_plain
    assert "(Trainer, Unit 5, p.5–p.6)" in md_plain
    assert "(Trainer, Unit 5, p.7)" in md_plain
    assert "(Trainer, Unit 5, p.9)" in md_plain
    assert "(Pilot, Unit 5, p.8)" in md_plain

    def fake_provider(heading: str, chunks: Sequence[ChunkRecord]) -> PatterBlock | None:
        if heading != "Hand-over/take-over Procedure":
            return None
        return PatterBlock(
            provenance="generated",
            disclaimer="Draft for review only.",
            lines=(PatterLine("Confirm control transfer.", (Citation("trainer", "5", 5),)),),
        )

    guide_gen = build_unit_guide(TRAINER_UNIT5, patter_provider=fake_provider)
    md_gen = render_unit_guide_markdown(guide_gen)

    assert REFERENCE_PATTER_BADGE in md_gen
    assert GENERATED_PATTER_BADGE in md_gen
    assert "Draft for review only." in md_gen
    assert "- Confirm control transfer. (Trainer, Unit 5, p.5)" in md_gen


# ---------------------------------------------------------------------------
# CLI smoke tests (writes only to tmp_path)
# ---------------------------------------------------------------------------


def test_cli_builds_html_and_markdown_to_out_file(tmp_path: Path):
    cli = _load_cli_module()

    html_out = tmp_path / "unit-05.html"
    rc_html = cli.main(["--unit", "05", "--format", "html", "--out", str(html_out)])
    assert rc_html == 0
    html_text = html_out.read_text(encoding="utf-8")
    assert "<!DOCTYPE html>" in html_text
    assert REFERENCE_PATTER_BADGE in html_text
    assert "(Trainer, Unit 5, p.5–p.6)" in html_text
    assert "(Pilot, Unit 5, p.8)" in html_text

    md_out = tmp_path / "unit-05.md"
    rc_md = cli.main(["--unit", "5", "--format", "md", "--out", str(md_out)])
    assert rc_md == 0
    md_text = md_out.read_text(encoding="utf-8")
    assert "# Unit 5 — Primary Effects of Controls" in md_text
    assert REFERENCE_PATTER_BADGE in md_text


# ---------------------------------------------------------------------------
# Stage 4 Patter integration & fail-closed provenance invariants
# ---------------------------------------------------------------------------


def test_stage4_patter_wires_directly_into_unit_guide_via_canonical_patter_line():
    import json
    from instructamate import stage4_patter
    from instructamate.stage3_retrieve import ParentHit
    from instructamate.unit_guide import patter_block_from_generated

    assert PatterLine is stage4_patter.PatterLine

    class _FakeCompleter:
        def complete(self, system: str, user: str) -> str:
            del system, user
            return json.dumps(
                {
                    "grounded": True,
                    "lines": [
                        {
                            "text": "Formal handover: your aircraft — my aircraft.",
                            "citations": [{"source": "trainer", "unit": "5", "page": 5}],
                        }
                    ],
                }
            )

    def stage4_provider(
        heading: str, chunks: Sequence[ChunkRecord]
    ) -> PatterBlock | None:
        if heading != "Hand-over/take-over Procedure":
            return None
        parent = chunks[0]
        hit = ParentHit(
            id=parent.id,
            source=parent.source,
            unit=parent.unit,
            pages=tuple(parent.pages),
            heading_path=tuple(parent.heading_path),
            text=parent.text,
            content_type=parent.content_type,
        )
        res = stage4_patter.generate_patter_from_parents(
            heading, [hit], _FakeCompleter()
        )
        return patter_block_from_generated(res)

    guide = build_unit_guide(TRAINER_UNIT5, patter_provider=stage4_provider)
    handover = next(
        ex
        for ex in guide.flight_exercises.exercises
        if ex.heading == "Hand-over/take-over Procedure"
    )
    assert handover.patter is not None
    assert handover.patter.provenance == "generated"
    assert handover.patter.heading == "Generated Patter"
    assert handover.patter.citations == (Citation("trainer", "5", 5),)
    assert GENERATED_PATTER_BADGE in render_unit_guide_html(guide)

    ungrounded = stage4_patter.GeneratedPatterResult(
        grounded=False,
        provenance="generated",
        disclaimer=stage4_patter.AI_PATTER_DISCLAIMER,
        exercise="Hand-over",
        lines=(),
        citations=(),
    )
    assert patter_block_from_generated(ungrounded) is None


def test_generated_patter_block_rejects_uncited_empty_or_bare_string_lines():
    with pytest.raises(ValueError, match="at least one cited PatterLine"):
        PatterBlock(provenance="generated")

    with pytest.raises(TypeError, match="PatterLine"):
        PatterBlock(provenance="generated", lines=("Uncited bare line",))  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="at least one citation"):
        PatterBlock(
            provenance="generated",
            lines=(PatterLine(text="Invented VNE 200kt", citations=()),),
        )


def test_preamble_patter_and_multiple_reference_patter_chunks_are_preserved(tmp_path: Path):
    md = """\
---
source: trainer
unit: 99
unit_name: Synthetic Patter Checks
revision: "1.0"
---

# Unit 99 — Synthetic Patter Checks

<!-- page: 99-1 -->

## FLIGHT EXERCISES
<!-- content_type: exercise -->

General setup before individual manoeuvres.

### Suggested Patter
<!-- content_type: reference_patter -->

- Preamble verbatim patter line.

### Dual Demo
<!-- content_type: exercise -->

First and second demo under one heading.

#### Suggested Patter
<!-- content_type: reference_patter -->

- First verbatim patter block.

<!-- page: 99-2 -->

#### Suggested Patter
<!-- content_type: reference_patter -->

- Second verbatim patter block.
"""
    md_file = tmp_path / "unit-99.md"
    md_file.write_text(md, encoding="utf-8")

    guide = build_unit_guide(md_file)
    assert guide.flight_exercises is not None
    assert guide.flight_exercises.preamble is not None
    assert guide.flight_exercises.preamble.patter is not None
    assert "Preamble verbatim patter line." in guide.flight_exercises.preamble.patter.text

    html_out = render_unit_guide_html(guide)
    md_out = render_unit_guide_markdown(guide)
    assert "Preamble verbatim patter line." in html_out
    assert "Preamble verbatim patter line." in md_out
    assert "First verbatim patter block." in html_out
    assert "Second verbatim patter block." in html_out
    assert "First verbatim patter block." in md_out
    assert "Second verbatim patter block." in md_out


def test_pilot_reference_rejects_wrong_unit_or_source():
    pilot_u1 = CORPUS_MD / "pilot" / "unit-01.md"
    with pytest.raises(ValueError, match="does not match trainer unit"):
        build_unit_guide(TRAINER_UNIT5, pilot_md_path=pilot_u1)
    with pytest.raises(ValueError, match="source='pilot'"):
        build_unit_guide(TRAINER_UNIT5, pilot_md_path=TRAINER_UNIT5)
