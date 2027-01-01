from __future__ import annotations

import math
from collections.abc import Sequence


def reciprocal_rank_fusion(
    rankings: Sequence[Sequence[str]],
    k: int = 60,
    top_k: int = 10,
    weights: Sequence[float] | None = None,
) -> list[tuple[str, float]]:
    """Fuse ranked doc-ID lists using RRF: sum(weight_i / (k + rank_i))."""
    if k < 0:
        raise ValueError(f"k must be non-negative, got {k!r}.")
    if weights is not None:
        if len(weights) != len(rankings):
            raise ValueError(
                f"weights length ({len(weights)}) must match rankings length ({len(rankings)})."
            )
        for i, w in enumerate(weights):
            if not math.isfinite(w) or w < 0.0:
                raise ValueError(f"weight at index {i} must be finite and >= 0, got {w!r}.")
        resolved_weights = [float(w) for w in weights]
    else:
        resolved_weights = [1.0] * len(rankings)

    if top_k <= 0 or not rankings:
        return []

    scores: dict[str, float] = {}
    for ranking, weight in zip(rankings, resolved_weights):
        seen: set[str] = set()
        rank = 0
        for doc_id in ranking:
            if doc_id in seen:
                continue
            seen.add(doc_id)
            rank += 1
            scores[doc_id] = scores.get(doc_id, 0.0) + weight / (k + rank)

    fused = sorted(scores.items(), key=lambda item: (-item[1], item[0]))
    return fused[:top_k]
