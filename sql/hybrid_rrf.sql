-- Companion PostgreSQL hybrid search query: tsvector (GIN) + pgvector (HNSW) + RRF.
--
-- Schema & index setup (run once in Postgres with pgvector installed):
--   CREATE EXTENSION IF NOT EXISTS vector;
--
--   CREATE TABLE documents (
--       id        TEXT PRIMARY KEY,
--       content   TEXT NOT NULL,
--       metadata  JSONB NOT NULL DEFAULT '{}'::jsonb,
--       tsv       tsvector GENERATED ALWAYS AS (to_tsvector('english', content)) STORED,
--       embedding vector(1536) NOT NULL
--   );
--
--   CREATE INDEX documents_tsv_gin_idx
--       ON documents USING gin (tsv);
--
--   CREATE INDEX documents_embedding_hnsw_idx
--       ON documents USING hnsw (embedding vector_cosine_ops)
--       WITH (m = 16, ef_construction = 64);
--
-- Parameters:
--   $1  text    Query text (parsed with plainto_tsquery; swap for websearch_to_tsquery if needed)
--   $2  vector  Query embedding matching documents.embedding dimensions
--   $3  int     RRF smoothing constant k (commonly 60)
--   $4  int     Maximum number of fused results to return

WITH params AS (
    SELECT
        plainto_tsquery('english', $1::text) AS tsq,
        $2::vector                           AS qvec,
        $3::double precision                 AS rrf_k,
        GREATEST($4::int * 4, 40)            AS candidate_limit,
        $4::int                              AS result_limit
),
fts_candidates AS (
    SELECT
        d.id,
        ROW_NUMBER() OVER (
            ORDER BY ts_rank_cd(d.tsv, p.tsq) DESC, d.id ASC
        ) AS rank
    FROM documents AS d
    CROSS JOIN params AS p
    WHERE p.tsq <> ''::tsquery
      AND d.tsv @@ p.tsq
    ORDER BY ts_rank_cd(d.tsv, p.tsq) DESC, d.id ASC
    LIMIT (SELECT candidate_limit FROM params)
),
vector_candidates AS (
    SELECT
        d.id,
        ROW_NUMBER() OVER (
            ORDER BY (d.embedding <=> p.qvec) ASC, d.id ASC
        ) AS rank
    FROM documents AS d
    CROSS JOIN params AS p
    ORDER BY (d.embedding <=> p.qvec) ASC, d.id ASC
    LIMIT (SELECT candidate_limit FROM params)
),
fused AS (
    SELECT
        COALESCE(f.id, v.id) AS id,
        f.rank               AS bm25_rank,
        v.rank               AS vector_rank,
        COALESCE(1.0 / ((SELECT rrf_k FROM params) + f.rank), 0.0)
        + COALESCE(1.0 / ((SELECT rrf_k FROM params) + v.rank), 0.0) AS rrf_score
    FROM fts_candidates AS f
    FULL OUTER JOIN vector_candidates AS v
        ON f.id = v.id
)
SELECT
    d.id,
    d.content,
    d.metadata,
    fused.rrf_score,
    fused.bm25_rank,
    fused.vector_rank
FROM fused
JOIN documents AS d
    ON d.id = fused.id
ORDER BY fused.rrf_score DESC, d.id ASC
LIMIT (SELECT result_limit FROM params);
