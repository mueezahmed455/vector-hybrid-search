from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

from .bm25 import BM25Index
from .fusion import reciprocal_rank_fusion
from .vector import VectorIndex, _validate_vector

SearchMode = Literal["hybrid", "bm25", "vector"]
_VALID_MODES = frozenset(("hybrid", "bm25", "vector"))


@dataclass(frozen=True, slots=True)
class Document:
    doc_id: str
    text: str
    vector: tuple[float, ...]
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class SearchResult:
    doc_id: str
    score: float
    text: str
    metadata: dict[str, Any] = field(default_factory=dict)
    bm25_rank: int | None = None
    vector_rank: int | None = None


class HybridIndex:
    """In-memory hybrid index combining Okapi BM25, exact cosine search, and RRF."""

    def __init__(self, dim: int | None = None, k1: float = 1.5, b: float = 0.75) -> None:
        self._bm25 = BM25Index(k1=k1, b=b)
        self._vector = VectorIndex(dim=dim)
        self._docs: dict[str, Document] = {}

    def __len__(self) -> int:
        return len(self._docs)

    def add(
        self,
        doc_id: str,
        text: str,
        vector: Sequence[float],
        metadata: dict[str, Any] | None = None,
    ) -> None:
        # Validate before mutating BM25/docs so a bad vector never splits index state.
        validated = _validate_vector(vector, expected_dim=self._vector.dim)
        self._vector.add(doc_id, validated)
        self._bm25.add(doc_id, text)
        self._docs[doc_id] = Document(
            doc_id=doc_id,
            text=text,
            vector=validated,
            metadata=dict(metadata) if metadata else {},
        )

    def search(
        self,
        query_text: str,
        query_vector: Sequence[float] | None,
        mode: SearchMode = "hybrid",
        top_k: int = 5,
        rrf_k: int = 60,
        weights: Sequence[float] | None = None,
    ) -> list[SearchResult]:
        if mode not in _VALID_MODES:
            raise ValueError(f"Unsupported mode {mode!r}; expected one of {sorted(_VALID_MODES)}.")
        if mode in ("hybrid", "vector") and query_vector is None:
            raise ValueError(f"query_vector is required for mode={mode!r}.")

        if mode == "bm25":
            hits = self._bm25.search(query_text, top_k=top_k)
            return [
                SearchResult(
                    doc_id=doc_id,
                    score=score,
                    text=self._docs[doc_id].text,
                    metadata=self._docs[doc_id].metadata,
                    bm25_rank=rank,
                )
                for rank, (doc_id, score) in enumerate(hits, start=1)
            ]

        assert query_vector is not None
        if mode == "vector":
            hits = self._vector.search(query_vector, top_k=top_k)
            return [
                SearchResult(
                    doc_id=doc_id,
                    score=score,
                    text=self._docs[doc_id].text,
                    metadata=self._docs[doc_id].metadata,
                    vector_rank=rank,
                )
                for rank, (doc_id, score) in enumerate(hits, start=1)
            ]

        pool_size = len(self._docs)
        bm25_hits = self._bm25.search(query_text, top_k=pool_size)
        vector_hits = self._vector.search(query_vector, top_k=pool_size)

        bm25_ids = [doc_id for doc_id, _ in bm25_hits]
        vector_ids = [doc_id for doc_id, _ in vector_hits]
        bm25_ranks = {doc_id: rank for rank, doc_id in enumerate(bm25_ids, start=1)}
        vector_ranks = {doc_id: rank for rank, doc_id in enumerate(vector_ids, start=1)}

        fused = reciprocal_rank_fusion(
            [bm25_ids, vector_ids],
            k=rrf_k,
            top_k=top_k,
            weights=weights,
        )
        return [
            SearchResult(
                doc_id=doc_id,
                score=score,
                text=self._docs[doc_id].text,
                metadata=self._docs[doc_id].metadata,
                bm25_rank=bm25_ranks.get(doc_id),
                vector_rank=vector_ranks.get(doc_id),
            )
            for doc_id, score in fused
        ]
