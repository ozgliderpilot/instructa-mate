"""Stage-3 retrieval: vector / hybrid children → expand → parent rerank (#35–#37).

Public seams (ADR 0005 ablation steps 1–3):

- :func:`expand_to_unique_parents` — child hits → parent ids (best-child order)
- :func:`retrieve_parents` — embed query → children (vector or ``$rankFusion``)
  → expand → optional parent ``rerank-2.5`` → top P
- :class:`ParentHit` — parent chunk with citation metadata
- :class:`ParentReranker` / :class:`VoyageReranker` — rerank parent texts
- :data:`PRIMARY_CONTENT_TYPES` — CONTEXT.md primary roles (query-time filter)
- :data:`GUIDE_SOURCES` — Pilot+Trainer (lesson planning); Q&A leaves sources unset
- :data:`DEFAULT_N` / :data:`DEFAULT_P` — ADR 0005 starting widths (N=70, P=10)
- :data:`RERANK_MODEL` — Voyage ``rerank-2.5``
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal, Protocol, Sequence

from instructamate.stage2_chunker import PRIMARY_CONTENT_TYPES
from instructamate.stage3_ingest import SEARCH_INDEX_NAME, VECTOR_INDEX_NAME

__all__ = [
    "DEFAULT_N",
    "DEFAULT_P",
    "GUIDE_SOURCES",
    "PRIMARY_CONTENT_TYPES",
    "ParentHit",
    "ParentReranker",
    "QueryEmbedder",
    "RERANK_MODEL",
    "VoyageReranker",
    "expand_to_unique_parents",
    "retrieve_parents",
]

DEFAULT_N = 70
DEFAULT_P = 10
RERANK_MODEL = "rerank-2.5"

#: Pilot + Trainer guides. Lesson planning filters to this; Q&A leaves ``sources``
#: unset so ``other`` (MOSP 2, training manuals, AEI) is included.
GUIDE_SOURCES: tuple[str, ...] = ("pilot", "trainer")

#: Stable ``$in`` list for the vector-search content_type filter.
_PRIMARY_CONTENT_TYPE_FILTER = sorted(PRIMARY_CONTENT_TYPES)

#: Citation fields loaded when expanding child hits to parents.
_PARENT_PROJECTION = {
    "_id": 1,
    "source": 1,
    "unit": 1,
    "pages": 1,
    "heading_path": 1,
    "text": 1,
    "content_type": 1,
}

_CHILD_HIT_PROJECT = {"$project": {"_id": 1, "parent_id": 1}}


class QueryEmbedder(Protocol):
    """Thin port over Voyage (or a fake) — embed a retrieval query."""

    def embed_query(self, text: str) -> list[float]:
        """Return one embedding vector (``input_type=query``)."""


class ParentReranker(Protocol):
    """Thin port over Voyage rerank (or a fake) — order parent texts by relevance."""

    def rerank(
        self,
        query: str,
        documents: Sequence[str],
        *,
        top_k: int | None = None,
    ) -> list[int]:
        """Return document indices in descending relevance order (length ``top_k``)."""


@dataclass(frozen=True)
class ParentHit:
    """A Parent Chunk returned by retrieval, with citation metadata intact."""

    id: str
    source: str
    unit: str
    pages: tuple[str, ...]
    heading_path: tuple[str, ...]
    text: str
    content_type: str


class VoyageReranker:
    """Explicit Voyage parent rerank (``rerank-2.5``)."""

    def __init__(
        self,
        api_key: str | None = None,
        *,
        model: str = RERANK_MODEL,
        client: Any | None = None,
    ) -> None:
        if client is None:
            import voyageai

            client = voyageai.Client(api_key=api_key)
        self._client = client
        self.model = model

    def rerank(
        self,
        query: str,
        documents: Sequence[str],
        *,
        top_k: int | None = None,
    ) -> list[int]:
        if not documents:
            return []
        result = self._client.rerank(
            query,
            list(documents),
            model=self.model,
            top_k=top_k,
        )
        return [item.index for item in result.results]


def expand_to_unique_parents(child_hits: Sequence[dict[str, Any]]) -> list[str]:
    """Return unique ``parent_id`` values in best-child-hit order."""
    return list(dict.fromkeys(hit["parent_id"] for hit in child_hits))


def retrieve_parents(
    query: str,
    collection: Any,
    embedder: QueryEmbedder,
    *,
    n: int = DEFAULT_N,
    p: int = DEFAULT_P,
    fusion: Literal["vector", "hybrid"] = "vector",
    reranker: ParentReranker | None = None,
    sources: Sequence[str] | None = None,
    content_types: Sequence[str] | None = None,
) -> list[ParentHit]:
    """Search primary children, expand/dedupe parents, optionally rerank, top ``p``.

    ``fusion="vector"`` (ablation step 1): embed → ``$vectorSearch`` (limit ``n``).

    ``fusion="hybrid"`` (ablation step 2): embed → server-side ``$rankFusion`` of
    vector + full-text child rankings (each channel ``n``, keep ``n`` fused) →
    same expand path.

    ``reranker`` (ablation step 3): after expand, rerank unique parent texts with
    Voyage ``rerank-2.5``, then keep top ``p``. Without a reranker, parents stay in
    best-child order (truncated to ``p``).

    ``sources`` is a query-time filter on chunk ``source`` (already a vector-index
    filter field). ``None`` searches the whole corpus. Lesson planning passes
    :data:`GUIDE_SOURCES`; Q&A leaves this unset so ``other`` is included.

    ``content_types`` optionally overrides the default primary ``content_type``
    filter (e.g. excluding ``reference_patter`` during Generated Patter grounding).
    """
    source_filter = _normalize_sources(sources)
    content_type_filter = _normalize_content_types(content_types)
    query_vector = embedder.embed_query(query)
    if fusion == "hybrid":
        pipeline = _hybrid_child_pipeline(
            query, query_vector, n, source_filter, content_type_filter
        )
    else:
        pipeline = [
            _vector_search_stage(query_vector, n, source_filter, content_type_filter),
            _CHILD_HIT_PROJECT,
        ]

    child_hits = list(collection.aggregate(pipeline))
    parent_ids = expand_to_unique_parents(child_hits)
    if not parent_ids:
        return []

    by_id = {
        doc["_id"]: doc
        for doc in collection.find({"_id": {"$in": parent_ids}}, _PARENT_PROJECTION)
    }

    candidates: list[ParentHit] = []
    for parent_id in parent_ids:
        doc = by_id.get(parent_id)
        if doc is None:
            continue
        candidates.append(
            ParentHit(
                id=doc["_id"],
                source=doc["source"],
                unit=doc["unit"],
                pages=tuple(doc["pages"]),
                heading_path=tuple(doc["heading_path"]),
                text=doc["text"],
                content_type=doc["content_type"],
            )
        )

    if not candidates:
        return []

    if reranker is None:
        return candidates[:p]

    ranked_indices = reranker.rerank(
        query,
        [hit.text for hit in candidates],
        top_k=p,
    )
    return [candidates[i] for i in ranked_indices if i < len(candidates)]


def _hybrid_child_pipeline(
    query: str,
    query_vector: list[float],
    n: int,
    sources: list[str] | None,
    content_types: list[str],
) -> list[dict[str, Any]]:
    return [
        {
            "$rankFusion": {
                "input": {
                    "pipelines": {
                        "vector": [
                            _vector_search_stage(query_vector, n, sources, content_types)
                        ],
                        "fullText": [
                            {
                                "$search": {
                                    "index": SEARCH_INDEX_NAME,
                                    "compound": {
                                        "must": [
                                            {
                                                "text": {
                                                    "query": query,
                                                    "path": "text",
                                                }
                                            }
                                        ],
                                        "filter": _search_filters(sources, content_types),
                                    },
                                }
                            },
                            {"$limit": n},
                        ],
                    }
                }
            }
        },
        {"$limit": n},
        _CHILD_HIT_PROJECT,
    ]


def _vector_search_stage(
    query_vector: list[float],
    n: int,
    sources: list[str] | None,
    content_types: list[str],
) -> dict[str, Any]:
    return {
        "$vectorSearch": {
            "index": VECTOR_INDEX_NAME,
            "path": "embedding",
            "queryVector": query_vector,
            "numCandidates": max(n * 10, 50),
            "limit": n,
            "filter": _vector_filter(sources, content_types),
        }
    }


def _normalize_sources(sources: Sequence[str] | None) -> list[str] | None:
    if sources is None:
        return None
    normalized = sorted({name.strip() for name in sources if name.strip()})
    if not normalized:
        raise ValueError("sources must be a non-empty sequence of source names")
    return normalized


def _normalize_content_types(content_types: Sequence[str] | None) -> list[str]:
    if content_types is None:
        return _PRIMARY_CONTENT_TYPE_FILTER
    normalized = sorted({name.strip() for name in content_types if name.strip()})
    if not normalized:
        raise ValueError("content_types must be a non-empty sequence of role names")
    return normalized


def _vector_filter(
    sources: list[str] | None,
    content_types: list[str],
) -> dict[str, Any]:
    filt: dict[str, Any] = {
        "kind": {"$eq": "child"},
        "content_type": {"$in": content_types},
    }
    if sources is not None:
        filt["source"] = {"$in": sources}
    return filt


def _search_filters(
    sources: list[str] | None,
    content_types: list[str],
) -> list[dict[str, Any]]:
    filters: list[dict[str, Any]] = [
        {"equals": {"path": "kind", "value": "child"}},
        {"in": {"path": "content_type", "value": content_types}},
    ]
    if sources is not None:
        filters.append({"in": {"path": "source", "value": sources}})
    return filters
