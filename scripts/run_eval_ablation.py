"""Run Stage 3 ablation curve on the golden set or GPC unit tests (#40).

Scores recall@k, automated refusal, and (optional) LLM-as-judge citation
faithfulness / groundedness / answer correctness for vector → hybrid →
hybrid+rerank. Prints each question/answer as it finishes.

Requires MONGODB_URI and VOYAGE_API_KEY. ANTHROPIC_API_KEY enables refusal +
judge metrics. LANGFUSE_PUBLIC_KEY + LANGFUSE_SECRET_KEY enable Langfuse traces
(install optional ``eval`` extra).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from instructamate.stage3_ingest import VoyageEmbedder, chunks_collection
from instructamate.stage3_retrieve import GUIDE_SOURCES, VoyageReranker
from instructamate.stage4_qa import AnthropicCompleter
from instructamate.stage5_eval import (
    CompleterJudge,
    ItemEvalResult,
    LangfuseTracer,
    NullTracer,
    load_golden_set,
    load_gpc_unit_tests,
    render_sme_worksheet_markdown,
    run_ablation_curve,
    sample_for_sme_review,
)


def _load_dotenv() -> None:
    env = ROOT / ".env"
    if not env.exists():
        return
    for line in env.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


def _fmt_flag(name: str, value: bool | float | None) -> str:
    if value is None:
        return f"{name}=—"
    if isinstance(value, bool):
        return f"{name}={'✓' if value else '✗'}"
    return f"{name}={value:.2f}"


def _print_item(row: ItemEvalResult) -> None:
    answer = "(no Q&A)"
    if row.result is not None:
        answer = row.result.answer
        if row.result.citations:
            cites = ", ".join(
                f"{c.source}:{c.unit}:p{c.page}" for c in row.result.citations
            )
            answer = f"{answer}\n    cites: {cites}"

    metrics = "  ".join(
        [
            _fmt_flag("recall", row.recall),
            _fmt_flag("refusal_ok", row.refusal_ok),
            _fmt_flag("faithful", row.faithful),
            _fmt_flag("grounded", row.grounded),
            _fmt_flag("correct", row.correct),
        ]
    )
    print(
        f"\n[{row.step} {row.index}/{row.total}] {row.item.id}\n"
        f"  Q: {row.item.question}\n"
        f"  A: {answer}\n"
        f"  {metrics}",
        flush=True,
    )


def _serialize_item_result(row: ItemEvalResult) -> dict[str, Any]:
    return {
        "step": row.step,
        "index": row.index,
        "total": row.total,
        "item": {
            "id": row.item.id,
            "question": row.item.question,
            "expected_behavior": row.item.expected_behavior,
            "expected_answer": row.item.expected_answer,
            "citations": [
                {"source": c.source, "unit": c.unit, "page": c.page}
                for c in row.item.citations
            ],
            "category": row.item.category,
            "content_type": row.item.content_type,
            "difficulty": row.item.difficulty,
            "verified_absent_terms": list(row.item.verified_absent_terms),
        },
        "result": (
            None
            if row.result is None
            else {
                "grounded": row.result.grounded,
                "answer": row.result.answer,
                "citations": [
                    {"source": c.source, "unit": c.unit, "page": c.page}
                    for c in row.result.citations
                ],
            }
        ),
        "recall": row.recall,
        "refusal_ok": row.refusal_ok,
        "faithful": row.faithful,
        "grounded": row.grounded,
        "correct": row.correct,
        "faithfulness_rationale": row.faithfulness_rationale,
        "groundedness_rationale": row.groundedness_rationale,
        "correctness_rationale": row.correctness_rationale,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset",
        choices=("golden", "gpc"),
        default="golden",
        help="Evaluation dataset: golden set or GPC club unit tests (default: golden)",
    )
    parser.add_argument(
        "--sources",
        choices=("all", "guides"),
        default="all",
        help="Retrieval source filter: whole corpus (all) or Pilot+Trainer only (guides)",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="Evaluate only the first N items (0 = all)",
    )
    parser.add_argument(
        "--k",
        type=int,
        default=10,
        help="recall@k cutoff (default: 10 = DEFAULT_P)",
    )
    parser.add_argument(
        "--no-judge",
        action="store_true",
        help="Skip LLM-as-judge faithfulness/groundedness/correctness",
    )
    parser.add_argument(
        "--no-qa",
        action="store_true",
        help="Skip refuse-or-cite Q&A (recall-only curve)",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Write JSON summary report to this path",
    )
    parser.add_argument(
        "--details-out",
        type=Path,
        default=None,
        help="Write per-item evaluation results JSON to this path",
    )
    parser.add_argument(
        "--sme-sample-out",
        type=Path,
        default=None,
        help="Write Markdown SME calibration worksheet to this path",
    )
    parser.add_argument(
        "--sme-fraction",
        type=float,
        default=0.2,
        help="Fraction of items to sample for SME review (default: 0.2)",
    )
    args = parser.parse_args()
    if not (0.0 < args.sme_fraction <= 1.0):
        print(
            f"--sme-fraction must be in (0.0, 1.0], got {args.sme_fraction!r}",
            file=sys.stderr,
        )
        return 2
    _load_dotenv()

    if not os.environ.get("MONGODB_URI") or not os.environ.get("VOYAGE_API_KEY"):
        print("MONGODB_URI and VOYAGE_API_KEY are required", file=sys.stderr)
        return 2

    items = load_gpc_unit_tests() if args.dataset == "gpc" else load_golden_set()
    if args.limit and args.limit > 0:
        items = items[: args.limit]

    sources = GUIDE_SOURCES if args.sources == "guides" else None

    completer = None
    judge = None
    if not args.no_qa:
        if not os.environ.get("ANTHROPIC_API_KEY"):
            print("ANTHROPIC_API_KEY required unless --no-qa", file=sys.stderr)
            return 2
        completer = AnthropicCompleter()
        if not args.no_judge:
            judge = CompleterJudge(completer)

    if os.environ.get("LANGFUSE_PUBLIC_KEY") and os.environ.get("LANGFUSE_SECRET_KEY"):
        tracer = LangfuseTracer()
    else:
        tracer = NullTracer()
        print("Langfuse keys absent — tracing disabled", file=sys.stderr)

    print(
        f"Running ablation on {len(items)} items "
        f"(dataset={args.dataset}, sources={args.sources}, "
        f"qa={'off' if args.no_qa else 'on'}, "
        f"judge={'off' if args.no_judge or args.no_qa else 'on'})",
        flush=True,
    )

    item_rows: list[ItemEvalResult] = []

    def _on_item(row: ItemEvalResult) -> None:
        item_rows.append(row)
        _print_item(row)

    collection = chunks_collection(os.environ["MONGODB_URI"])
    points = run_ablation_curve(
        items,
        collection,
        embedder=VoyageEmbedder(),
        completer=completer,
        judge=judge,
        reranker=VoyageReranker(),
        k=args.k,
        sources=sources,
        tracer=tracer,
        on_item=_on_item,
    )

    report = {
        "dataset": args.dataset,
        "sources": list(sources) if sources is not None else "all",
        "items": len(items),
        "k": args.k,
        "points": [
            {
                "step": p.step,
                "recall_at_k": p.recall_at_k,
                "refusal_accuracy": p.refusal_accuracy,
                "faithfulness": p.faithfulness,
                "groundedness": p.groundedness,
                "correctness": p.correctness,
            }
            for p in points
        ],
    }
    text = json.dumps(report, indent=2)
    print("\n=== summary ===", flush=True)
    print(text, flush=True)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text + "\n", encoding="utf-8")
    if args.details_out is not None:
        details_payload = {
            "dataset": args.dataset,
            "sources": list(sources) if sources is not None else "all",
            "k": args.k,
            "rows": [_serialize_item_result(row) for row in item_rows],
        }
        args.details_out.parent.mkdir(parents=True, exist_ok=True)
        args.details_out.write_text(
            json.dumps(details_payload, indent=2) + "\n",
            encoding="utf-8",
        )
    if args.sme_sample_out is not None:
        sampled = sample_for_sme_review(item_rows, fraction=args.sme_fraction)
        worksheet = render_sme_worksheet_markdown(sampled)
        args.sme_sample_out.parent.mkdir(parents=True, exist_ok=True)
        args.sme_sample_out.write_text(worksheet, encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
