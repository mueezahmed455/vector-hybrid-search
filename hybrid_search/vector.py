from __future__ import annotations

import math
from collections.abc import Sequence


def _validate_vector(vector: Sequence[float], expected_dim: int | None = None) -> tuple[float, ...]:
    values = tuple(float(v) for v in vector)
    if not values:
        raise ValueError("Vector must be non-empty.")
    if expected_dim is not None and len(values) != expected_dim:
        raise ValueError(f"Expected vector dimension {expected_dim}, got {len(values)}.")
    for i, val in enumerate(values):
        if not math.isfinite(val):
            raise ValueError(f"Vector element at index {i} must be finite, got {val!r}.")
    if math.sqrt(sum(v * v for v in values)) == 0.0:
        raise ValueError("Zero-norm vector is not allowed for cosine similarity.")
    return values


def cosine_similarity(a: Sequence[float], b: Sequence[float]) -> float:
    """Exact cosine similarity with strict dimension, finiteness, and zero-norm checks."""
    va = _validate_vector(a)
    vb = _validate_vector(b, expected_dim=len(va))
    dot = sum(x * y for x, y in zip(va, vb))
    norm_a = math.sqrt(sum(x * x for x in va))
    norm_b = math.sqrt(sum(y * y for y in vb))
    # Clamp tiny floating-point overshoot (e.g. 1.0000000000000002).
    return max(-1.0, min(1.0, dot / (norm_a * norm_b)))


class VectorIndex:
    """Exact brute-force cosine similarity index for fixed-dimension float vectors."""

    def __init__(self, dim: int | None = None) -> None:
        if dim is not None and dim <= 0:
            raise ValueError(f"dim must be positive, got {dim!r}.")
        self.dim = dim
        self._vectors: dict[str, tuple[float, ...]] = {}

    def __len__(self) -> int:
        return len(self._vectors)

    def add(self, doc_id: str, vector: Sequence[float]) -> None:
        validated = _validate_vector(vector, expected_dim=self.dim)
        if self.dim is None:
            self.dim = len(validated)
        self._vectors[doc_id] = validated

    def search(self, query_vector: Sequence[float], top_k: int = 10) -> list[tuple[str, float]]:
        query = _validate_vector(query_vector, expected_dim=self.dim)
        if top_k <= 0 or not self._vectors:
            return []

        scored = [
            (doc_id, cosine_similarity(query, vec))
            for doc_id, vec in self._vectors.items()
        ]
        scored.sort(key=lambda item: (-item[1], item[0]))
        return scored[:top_k]
