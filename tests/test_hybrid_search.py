from __future__ import annotations

import math
import unittest

from hybrid_search import (
    BM25Index,
    HybridIndex,
    VectorIndex,
    cosine_similarity,
    reciprocal_rank_fusion,
    tokenize,
)
from hybrid_search.demo import DEMO_QUERY_TEXT, DEMO_QUERY_VECTOR, build_demo_index


class TestBM25(unittest.TestCase):
    def test_tokenize_lowercase_alphanumeric(self) -> None:
        self.assertEqual(tokenize("ERR-5042: PG_Pool Exhausted!"), ["err", "5042", "pg", "pool", "exhausted"])
        self.assertEqual(tokenize("   ---   "), [])

    def test_idf_formula_and_non_negative(self) -> None:
        idx = BM25Index()
        self.assertEqual(idx.idf("anything"), 0.0)

        idx.add("d1", "alpha beta")
        idx.add("d2", "alpha gamma")
        # N=2: alpha has df=2 -> log(1 + 0.5/2.5) > 0; beta has df=1 -> log(1 + 1.5/1.5)
        self.assertAlmostEqual(idx.idf("alpha"), math.log(1.0 + (2 - 2 + 0.5) / (2 + 0.5)))
        self.assertAlmostEqual(idx.idf("beta"), math.log(1.0 + (2 - 1 + 0.5) / (1 + 0.5)))
        self.assertGreater(idx.idf("alpha"), 0.0)
        self.assertGreater(idx.idf("beta"), idx.idf("alpha"))
        self.assertAlmostEqual(idx.idf("unseen"), math.log(1.0 + 2.5 / 0.5))

    def test_tf_saturation_and_length_normalization(self) -> None:
        idx = BM25Index(k1=1.5, b=0.75)
        idx.add("short", "socket timeout")
        idx.add("long", "socket timeout filler filler filler filler filler filler filler filler")
        idx.add("repeat", "socket socket timeout")

        results = idx.search("socket", top_k=3)
        ids = [doc_id for doc_id, _ in results]
        self.assertEqual(ids, ["repeat", "short", "long"])

    def test_empty_query_and_no_matches(self) -> None:
        idx = BM25Index()
        self.assertEqual(idx.search("hello"), [])
        idx.add("d1", "alpha beta")
        self.assertEqual(idx.search(""), [])
        self.assertEqual(idx.search("!!!"), [])
        self.assertEqual(idx.search("omega"), [])
        self.assertEqual(idx.search("alpha", top_k=0), [])

    def test_deterministic_tie_breaking(self) -> None:
        idx = BM25Index()
        idx.add("doc-c", "exact term")
        idx.add("doc-a", "exact term")
        idx.add("doc-b", "exact term")
        self.assertEqual([doc_id for doc_id, _ in idx.search("exact")], ["doc-a", "doc-b", "doc-c"])

    def test_overwrite_updates_stats(self) -> None:
        idx = BM25Index()
        idx.add("d1", "alpha beta")
        idx.add("d2", "gamma delta")
        idx.add("d1", "gamma epsilon")
        self.assertEqual(idx.search("alpha"), [])
        self.assertEqual(len(idx.search("gamma")), 2)


class TestVectorIndex(unittest.TestCase):
    def test_cosine_similarity_exact_values(self) -> None:
        self.assertAlmostEqual(cosine_similarity([1.0, 2.0], [2.0, 4.0]), 1.0)
        self.assertAlmostEqual(cosine_similarity([1.0, 0.0], [0.0, 1.0]), 0.0)
        self.assertAlmostEqual(cosine_similarity([1.0, 0.0], [-3.0, 0.0]), -1.0)

    def test_dimension_mismatch_raises(self) -> None:
        with self.assertRaises(ValueError):
            cosine_similarity([1.0, 0.0], [1.0, 0.0, 0.0])

        idx = VectorIndex(dim=3)
        with self.assertRaises(ValueError):
            idx.add("d1", [1.0, 0.0])
        idx.add("d1", [1.0, 0.0, 0.0])
        with self.assertRaises(ValueError):
            idx.search([1.0, 0.0])

    def test_zero_norm_and_non_finite_raise(self) -> None:
        with self.assertRaises(ValueError):
            cosine_similarity([0.0, 0.0], [1.0, 0.0])
        with self.assertRaises(ValueError):
            cosine_similarity([1.0, 0.0], [0.0, 0.0])
        with self.assertRaises(ValueError):
            cosine_similarity([math.nan, 1.0], [1.0, 0.0])
        with self.assertRaises(ValueError):
            cosine_similarity([math.inf, 1.0], [1.0, 0.0])

        idx = VectorIndex(dim=2)
        with self.assertRaises(ValueError):
            idx.add("zero", [0.0, 0.0])
        with self.assertRaises(ValueError):
            idx.search([0.0, 0.0])

    def test_invalid_dim_and_empty_vector_raise(self) -> None:
        with self.assertRaises(ValueError):
            VectorIndex(dim=0)
        with self.assertRaises(ValueError):
            VectorIndex(dim=-2)
        with self.assertRaises(ValueError):
            VectorIndex().add("empty", [])

    def test_deterministic_tie_breaking(self) -> None:
        idx = VectorIndex(dim=2)
        idx.add("doc-c", [2.0, 1.0])
        idx.add("doc-a", [1.0, 2.0])
        idx.add("doc-b", [2.0, 1.0])
        results = idx.search([1.0, 1.0], top_k=3)
        self.assertEqual([doc_id for doc_id, _ in results], ["doc-a", "doc-b", "doc-c"])


class TestRRF(unittest.TestCase):
    def test_exact_rrf_math(self) -> None:
        fused = reciprocal_rank_fusion([["a", "b", "c"], ["b", "d", "a"]], k=60, top_k=4)
        scores = dict(fused)
        self.assertAlmostEqual(scores["a"], 1.0 / 61 + 1.0 / 63)
        self.assertAlmostEqual(scores["b"], 1.0 / 62 + 1.0 / 61)
        self.assertAlmostEqual(scores["c"], 1.0 / 63)
        self.assertAlmostEqual(scores["d"], 1.0 / 62)
        # b (1/61+1/62) > a (1/61+1/63) > d (1/62) > c (1/63)
        self.assertEqual([doc_id for doc_id, _ in fused], ["b", "a", "d", "c"])

    def test_weighted_fusion(self) -> None:
        fused = reciprocal_rank_fusion([["a", "b"], ["b", "a"]], k=60, top_k=2, weights=[2.0, 1.0])
        scores = dict(fused)
        self.assertAlmostEqual(scores["a"], 2.0 / 61 + 1.0 / 62)
        self.assertAlmostEqual(scores["b"], 2.0 / 62 + 1.0 / 61)
        self.assertEqual(fused[0][0], "a")

    def test_dedup_within_single_ranking(self) -> None:
        fused = reciprocal_rank_fusion([["a", "a", "b"]], k=10, top_k=2)
        scores = dict(fused)
        self.assertAlmostEqual(scores["a"], 1.0 / 11)
        self.assertAlmostEqual(scores["b"], 1.0 / 12)

    def test_tie_breaking_and_validation(self) -> None:
        fused = reciprocal_rank_fusion([["z"], ["a"]], k=60, top_k=2)
        self.assertEqual([doc_id for doc_id, _ in fused], ["a", "z"])
        self.assertEqual(reciprocal_rank_fusion([["a"]], top_k=0), [])

        with self.assertRaises(ValueError):
            reciprocal_rank_fusion([["a"]], k=-1)
        with self.assertRaises(ValueError):
            reciprocal_rank_fusion([["a"], ["b"]], weights=[1.0])
        with self.assertRaises(ValueError):
            reciprocal_rank_fusion([["a"]], weights=[-0.5])


class TestHybridIndex(unittest.TestCase):
    def test_hybrid_beats_single_signals_on_demo_corpus(self) -> None:
        idx = build_demo_index()
        bm25 = idx.search(DEMO_QUERY_TEXT, None, mode="bm25", top_k=6)
        vector = idx.search(DEMO_QUERY_TEXT, DEMO_QUERY_VECTOR, mode="vector", top_k=6)
        hybrid = idx.search(DEMO_QUERY_TEXT, DEMO_QUERY_VECTOR, mode="hybrid", top_k=3)

        self.assertEqual(bm25[0].doc_id, "doc-keyword-decoy")
        self.assertNotIn("doc-synonym-only", [r.doc_id for r in bm25])
        self.assertEqual(vector[0].doc_id, "doc-synonym-only")
        self.assertEqual(hybrid[0].doc_id, "doc-exact-and-semantic")
        self.assertEqual(hybrid[0].bm25_rank, 2)
        self.assertEqual(hybrid[0].vector_rank, 2)

    def test_mode_and_atomicity_validation(self) -> None:
        idx = HybridIndex(dim=2)
        idx.add("d1", "postgres timeout", [1.0, 0.0], metadata={"env": "prod"})

        with self.assertRaises(ValueError):
            idx.add("bad", "secret unique token", [0.0, 0.0])
        # Failed add must not leak text into BM25.
        self.assertEqual(idx.search("unique", None, mode="bm25"), [])

        with self.assertRaises(ValueError):
            idx.search("postgres", None, mode="hybrid")
        with self.assertRaises(ValueError):
            idx.search("postgres", None, mode="vector")
        with self.assertRaises(ValueError):
            idx.search("postgres", [1.0, 0.0], mode="invalid")  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
