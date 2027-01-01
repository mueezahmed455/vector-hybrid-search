from __future__ import annotations

from .index import HybridIndex, SearchResult

# Fixed 6-D hand-crafted concept vectors (stand-in for a pluggable embedding model):
# [db_conn_exhaustion, network_reset, load_testing, auth_tokens, billing, frontend_ui]
DEMO_QUERY_TEXT = "pg pool exhausted ECONNRESET"
DEMO_QUERY_VECTOR = (0.95, 0.25, 0.0, 0.0, 0.0, 0.0)

DEMO_CORPUS: list[tuple[str, str, tuple[float, ...]]] = [
    (
        "doc-synonym-only",
        "PostgreSQL client sessions terminated abruptly during failover; raise connection ceiling.",
        (0.95, 0.25, 0.0, 0.0, 0.0, 0.0),
    ),
    (
        "doc-exact-and-semantic",
        "Postgres backend socket reset under peak traffic (ECONNRESET); tune idle timeout and max clients.",
        (0.88, 0.30, 0.0, 0.0, 0.0, 0.0),
    ),
    (
        "doc-keyword-decoy",
        "Synthetic load-test checklist: reproduce pg pool exhausted warnings against a staging MySQL mock.",
        (0.30, 0.05, 0.90, 0.0, 0.0, 0.0),
    ),
    (
        "doc-network-proxy",
        "Ingress proxy dropped upstream keep-alive sockets after TLS renegotiation timeout.",
        (0.55, 0.80, 0.0, 0.0, 0.0, 0.0),
    ),
    (
        "doc-auth-refresh",
        "JWT refresh tokens expire early when worker clocks drift beyond 30 seconds.",
        (0.10, 0.05, 0.0, 0.98, 0.0, 0.0),
    ),
    (
        "doc-billing-retry",
        "Invoice webhook delivery retries with exponential backoff on HTTP 503 responses.",
        (0.05, 0.10, 0.10, 0.0, 0.98, 0.0),
    ),
]


def build_demo_index() -> HybridIndex:
    index = HybridIndex(dim=6)
    for doc_id, text, vector in DEMO_CORPUS:
        index.add(doc_id, text, vector)
    return index


def _format_results(label: str, results: list[SearchResult]) -> str:
    lines = [f"=== {label} ==="]
    for rank, res in enumerate(results, start=1):
        ranks = []
        if res.bm25_rank is not None:
            ranks.append(f"bm25=#{res.bm25_rank}")
        if res.vector_rank is not None:
            ranks.append(f"vec=#{res.vector_rank}")
        detail = f" ({', '.join(ranks)})" if ranks else ""
        lines.append(f"  {rank}. {res.doc_id:<24} score={res.score:.6f}{detail}")
        lines.append(f"     {res.text}")
    return "\n".join(lines)


def main() -> None:
    index = build_demo_index()
    print(f"Query: {DEMO_QUERY_TEXT!r}")
    print(f"Embedding: {DEMO_QUERY_VECTOR}\n")
    for mode, label in (
        ("bm25", "BM25 Only (misses synonym match)"),
        ("vector", "Vector Only (misses exact error code)"),
        ("hybrid", "Hybrid RRF (k=60) — promotes exact + semantic match"),
    ):
        results = index.search(DEMO_QUERY_TEXT, DEMO_QUERY_VECTOR, mode=mode, top_k=3)
        print(_format_results(label, results))
        print()


if __name__ == "__main__":
    main()
