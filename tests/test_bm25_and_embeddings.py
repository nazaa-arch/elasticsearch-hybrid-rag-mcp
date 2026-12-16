import math
import unittest

from elasticsearch_hybrid_rag_mcp.bm25 import BM25Index, tokenize
from elasticsearch_hybrid_rag_mcp.embeddings import (
    HashedDenseEmbedder,
    cosine_similarity,
    l2_normalize,
)


class TestEmbeddings(unittest.TestCase):
    def test_hashed_embedder_deterministic_and_normalized(self) -> None:
        embedder = HashedDenseEmbedder(dimensions=64)
        v1 = embedder.embed("Elasticsearch hybrid BM25 vector search")
        v2 = embedder.embed("Elasticsearch hybrid BM25 vector search")
        self.assertEqual(len(v1), 64)
        self.assertEqual(v1, v2)
        norm = math.sqrt(sum(x * x for x in v1))
        self.assertAlmostEqual(norm, 1.0, places=6)

    def test_empty_text_returns_zero_vector(self) -> None:
        embedder = HashedDenseEmbedder(dimensions=32)
        v = embedder.embed("   ")
        self.assertEqual(v, [0.0] * 32)
        self.assertEqual(cosine_similarity(v, v), 0.0)

    def test_semantic_overlap_higher_than_unrelated(self) -> None:
        embedder = HashedDenseEmbedder(dimensions=128)
        q = embedder.embed("kubernetes pod crashloopbackoff memory limit")
        related = embedder.embed("kubernetes container pod OOM memory limit exceeded")
        unrelated = embedder.embed("quarterly payroll invoice tax reconciliation")
        self.assertGreater(cosine_similarity(q, related), cosine_similarity(q, unrelated))

    def test_cosine_dimension_mismatch_raises(self) -> None:
        with self.assertRaises(ValueError):
            cosine_similarity([1.0, 0.0], [1.0, 0.0, 0.0])

    def test_l2_normalize_zero_vector(self) -> None:
        self.assertEqual(l2_normalize([0.0, 0.0, 0.0]), [0.0, 0.0, 0.0])


class TestBM25(unittest.TestCase):
    def test_tokenize_removes_stopwords(self) -> None:
        tokens = tokenize("The quick fox is in the Elasticsearch index!")
        self.assertEqual(tokens, ["quick", "fox", "elasticsearch", "index"])

    def test_bm25_ranks_exact_rare_term_highest(self) -> None:
        idx = BM25Index()
        idx.add("doc1", "General enterprise search architecture guide")
        idx.add("doc2", "Runbook for ERR_ES_CIRCUIT_BREAKER_429 on production cluster")
        idx.add("doc3", "Cluster production deployment checklist")

        hits = idx.search("ERR_ES_CIRCUIT_BREAKER_429", top_k=3)
        self.assertEqual(len(hits), 1)
        self.assertEqual(hits[0].doc_id, "doc2")
        self.assertGreater(hits[0].score, 0.0)

    def test_bm25_update_and_remove(self) -> None:
        idx = BM25Index()
        idx.add("d1", "alpha beta gamma")
        idx.add("d2", "delta epsilon")
        self.assertEqual(len(idx), 2)

        idx.add("d1", "omega zeta")
        self.assertEqual(idx.search("alpha"), [])
        self.assertEqual(idx.search("omega")[0].doc_id, "d1")

        self.assertTrue(idx.remove("d1"))
        self.assertFalse(idx.remove("d1"))
        self.assertEqual(len(idx), 1)

    def test_bm25_candidate_filter_and_empty_queries(self) -> None:
        idx = BM25Index()
        idx.add("d1", "elasticsearch vector search")
        idx.add("d2", "elasticsearch bm25 search")

        filtered = idx.search("elasticsearch", candidate_ids=["d2"])
        self.assertEqual([h.doc_id for h in filtered], ["d2"])
        self.assertEqual(idx.search("the and of"), [])
        self.assertEqual(idx.search("elasticsearch", top_k=0), [])


if __name__ == "__main__":
    unittest.main()
