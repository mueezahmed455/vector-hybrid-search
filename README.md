# vector-hybrid-search

[![CI](https://github.com/mueezahmed455/vector-hybrid-search/actions/workflows/ci.yml/badge.svg)](https://github.com/mueezahmed455/vector-hybrid-search/actions/workflows/ci.yml)

Minimal, pure-stdlib Python 3.10+ hybrid search engine combining **Okapi BM25**, exact **cosine similarity**, and **Reciprocal Rank Fusion (RRF)**, plus a companion PostgreSQL `tsvector` + `pgvector` HNSW SQL query.

## Scope Note

This repository ships the pure-stdlib in-memory BM25 + cosine vector + RRF engine and the parameterized SQL template in [`sql/hybrid_rrf.sql`](sql/hybrid_rrf.sql). Live PostgreSQL execution, neural embedding generation, and approximate nearest-neighbor indexing are pluggable adapters outside this repo.

## Layout

- `hybrid_search/bm25.py` — Okapi BM25 (`k1=1.5`, `b=0.75`), lowercase alphanumeric tokenizer, non-negative IDF `log(1 + (N - df + 0.5) / (df + 0.5))`, deterministic `doc_id` tie-breaking.
- `hybrid_search/vector.py` — Exact fixed-dimension cosine similarity with strict dimension, finiteness, and zero-norm validation.
- `hybrid_search/fusion.py` — `reciprocal_rank_fusion(rankings, k=60, top_k=10, weights=None)` with duplicate-ID protection and deterministic tie-breaking.
- `hybrid_search/index.py` — `HybridIndex` exposing `search(query_text, query_vector, mode="hybrid"|"bm25"|"vector", top_k=5, rrf_k=60)`.
- `hybrid_search/demo.py` — Self-contained corpus showing hybrid RRF outranking BM25-only and vector-only retrieval.
- `sql/hybrid_rrf.sql` — Companion PostgreSQL `tsvector` (GIN) + `pgvector` (`hnsw`) unified RRF query (`$1` query text, `$2` query embedding, `$3` RRF `k`, `$4` limit).
- `tests/test_hybrid_search.py` — `unittest` suite (zero external dependencies).

## Run

```bash
python3 -m hybrid_search.demo
python3 -m unittest discover -v
```

## Companion SQL Parameters

| Param | Type | Meaning |
|-------|------|---------|
| `$1` | `text` | Query text (`plainto_tsquery('english', $1)`) |
| `$2` | `vector` | Query embedding matching `documents.embedding` |
| `$3` | `int` | RRF constant `k` (commonly `60`) |
| `$4` | `int` | Result limit |
