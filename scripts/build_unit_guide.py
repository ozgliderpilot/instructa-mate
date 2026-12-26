"""CLI script to build a static, fully-cited Unit Guide from verified Markdown.

Usage examples:
    python scripts/build_unit_guide.py --unit 05 --format html --out unit-05.html
    python scripts/build_unit_guide.py --unit 05 --format md
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path
from typing import Sequence

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from instructamate.unit_guide import (
    build_unit_guide,
    render_unit_guide_html,
    render_unit_guide_markdown,
)

DEFAULT_CORPUS_MD = ROOT / "corpus" / "md"
_UNIT_PARTS = re.compile(r"^(?P<num>\d+)(?P<suffix>[A-Za-z]*)$")


def _candidate_filenames(unit: str) -> list[str]:
    raw = unit.strip()
    candidates = [f"unit-{raw}.md"]
    match = _UNIT_PARTS.match(raw)
    if match:
        padded = f"{int(match.group('num')):02d}{match.group('suffix').upper()}"
        padded_name = f"unit-{padded}.md"
        if padded_name not in candidates:
            candidates.append(padded_name)
    return candidates


def _resolve_unit_file(directory: Path, unit: str) -> Path | None:
    for name in _candidate_filenames(unit):
        path = directory / name
        if path.is_file():
            return path
    return None


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate a static, fully-cited InstructaMate Unit Guide from verified Markdown."
    )
    parser.add_argument(
        "--unit",
        default="05",
        help="GFA Unit identifier (default: 05; accepts e.g. 5, 05, 13A).",
    )
    parser.add_argument(
        "--format",
        choices=("html", "md"),
        default="html",
        help="Output format: html or md (default: html).",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Optional output file path. Writes to stdout when omitted.",
    )
    parser.add_argument(
        "--corpus-dir",
        type=Path,
        default=DEFAULT_CORPUS_MD,
        help="Root directory of verified Markdown corpus (default: corpus/md).",
    )
    parser.add_argument(
        "--no-pilot",
        action="store_true",
        help="Omit the matching Pilot Guide cross-reference section.",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    trainer_dir = args.corpus_dir / "trainer"
    pilot_dir = args.corpus_dir / "pilot"

    trainer_path = _resolve_unit_file(trainer_dir, args.unit)
    if trainer_path is None:
        tried = ", ".join(str(trainer_dir / name) for name in _candidate_filenames(args.unit))
        print(f"error: Trainer Guide Markdown not found for unit {args.unit!r} (tried: {tried})", file=sys.stderr)
        return 1

    pilot_path = None if args.no_pilot else _resolve_unit_file(pilot_dir, args.unit)

    guide = build_unit_guide(trainer_path, pilot_md_path=pilot_path)
    rendered = (
        render_unit_guide_html(guide)
        if args.format == "html"
        else render_unit_guide_markdown(guide)
    )

    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(rendered, encoding="utf-8")
    else:
        if hasattr(sys.stdout, "reconfigure"):
            sys.stdout.reconfigure(encoding="utf-8")
        sys.stdout.write(rendered)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
