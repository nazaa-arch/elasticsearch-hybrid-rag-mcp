import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

from elasticsearch_hybrid_rag_mcp.es_client import (
    ElasticsearchRESTClient,
    InMemoryHybridStore,
)
from elasticsearch_hybrid_rag_mcp.rrf import linear_score_fusion, reciprocal_rank_fusion


class TestFusion(unittest.TestCase):
    def test_rrf_boosts_documents_in_both_lists(self) -> None:
        bm25 = [("doc_a", 8.0), ("doc_b", 5.0), ("doc_c", 2.0)]
        vector = [("doc_d", 0.91), ("doc_b", 0.85), ("doc_c", 0.70)]
        fused = reciprocal_rank_fusion([bm25, vector], rank_constant=60, top_k=4)

        scores = {r.doc_id: r for r in fused}
        # doc_b (rank 2 in both -> 2/62) and doc_c (rank 3 in both -> 2/63) beat single-list rank-1 doc_a (1/61)
        self.assertEqual(fused[0].doc_id, "doc_b")
        self.assertGreater(scores["doc_b"].score, scores["doc_a"].score)
        self.assertGreater(scores["doc_c"].score, scores["doc_a"].score)
        self.assertEqual(scores["doc_b"].bm25_rank, 2)
        self.assertEqual(scores["doc_b"].vector_rank, 2)
        self.assertIsNone(scores["doc_a"].vector_rank)

    def test_rrf_deduplicates_within_same_list(self) -> None:
        list1 = [("d1", 10.0), ("d1", 9.0), ("d2", 5.0)]
        fused = reciprocal_rank_fusion([list1], rank_constant=60, top_k=2)
        self.assertEqual([r.doc_id for r in fused], ["d1", "d2"])
        self.assertAlmostEqual(fused[0].score, 1.0 / 61.0)

    def test_linear_score_fusion_alpha_bounds(self) -> None:
        bm25 = [("d1", 10.0), ("d2", 0.0)]
        vec = [("d2", 0.9), ("d1", 0.1)]
        bm25_only = linear_score_fusion(bm25, vec, alpha=0.0, top_k=2)
        vec_only = linear_score_fusion(bm25, vec, alpha=1.0, top_k=2)
        self.assertEqual(bm25_only[0].doc_id, "d1")
        self.assertEqual(vec_only[0].doc_id, "d2")

        with self.assertRaises(ValueError):
            linear_score_fusion(bm25, vec, alpha=1.5)


class TestHybridStoreAndESClient(unittest.TestCase):
    def _build_store(self, path: Path | None = None) -> InMemoryHybridStore:
        store = InMemoryHybridStore(store_path=path)
        store.upsert(
            "kb-1",
            "Circuit Breaker Error 429",
            "HTTP 429 ERR_ES_CIRCUIT_BREAKER_429 happens when heap exceeds threshold.",
            namespace="sre",
            metadata={"severity": "sev1", "tags": ["elasticsearch", "runbook"]},
        )
        store.upsert(
            "kb-2",
            "Semantic Vector Compression",
            "Quantized dense_vector embeddings reduce RAM footprint in kNN graphs.",
            namespace="engineering",
            metadata={"severity": "info", "tags": ["vector", "knn"]},
        )
        store.upsert(
            "kb-3",
            "JVM Heap Sizing Guide",
            "Set heap size to 50 percent of node memory to prevent circuit breaker pressure.",
            namespace="sre",
            metadata={"severity": "sev2", "tags": ["jvm", "runbook"]},
        )
        return store

    def test_hybrid_modes_and_filtering(self) -> None:
        store = self._build_store()

        hybrid_hits = store.search("ERR_ES_CIRCUIT_BREAKER_429 heap", top_k=3, mode="hybrid")
        self.assertGreaterEqual(len(hybrid_hits), 2)
        self.assertEqual(hybrid_hits[0].doc_id, "kb-1")

        bm25_hits = store.search("Quantized dense_vector", top_k=2, mode="bm25")
        self.assertEqual(bm25_hits[0].doc_id, "kb-2")
        self.assertIsNotNone(bm25_hits[0].bm25_score)

        vec_hits = store.search("memory allocation pressure", top_k=2, mode="vector")
        self.assertTrue(len(vec_hits) > 0)
        self.assertIsNotNone(vec_hits[0].vector_score)

        ns_hits = store.search("heap", top_k=5, namespace="engineering")
        self.assertEqual(ns_hits, [])

        tag_hits = store.search("heap", top_k=5, filters={"tags": "runbook", "severity": "sev2"})
        self.assertEqual([h.doc_id for h in tag_hits], ["kb-3"])

    def test_persistence_save_and_reload(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store_file = Path(tmp) / "store.json"
            store1 = self._build_store(path=store_file)
            self.assertTrue(store_file.exists())

            store2 = InMemoryHybridStore(store_path=store_file)
            self.assertEqual(len(store2), 3)
            hits = store2.search("ERR_ES_CIRCUIT_BREAKER_429", top_k=1)
            self.assertEqual(hits[0].doc_id, "kb-1")

            self.assertTrue(store2.delete("kb-1"))
            store3 = InMemoryHybridStore(store_path=store_file)
            self.assertEqual(len(store3), 2)

    def test_es_rest_client_rrf_payload_and_mocked_search(self) -> None:
        client = ElasticsearchRESTClient(
            "http://localhost:9200",
            index="kb-prod",
            api_key="test-api-key",
        )
        body = client.build_rrf_search_body("circuit breaker", top_k=4, namespace="sre")
        self.assertEqual(body["size"], 4)
        rrf = body["retriever"]["rrf"]
        self.assertEqual(len(rrf["retrievers"]), 2)
        self.assertEqual(rrf["retrievers"][1]["knn"]["field"], "embedding")
        self.assertEqual(client._headers()["Authorization"], "ApiKey test-api-key")

        fake_response = {
            "hits": {
                "hits": [
                    {
                        "_id": "kb-1",
                        "_score": 0.0327,
                        "_source": {
                            "doc_id": "kb-1",
                            "title": "Runbook 429",
                            "content": "Throttle bulk requests.",
                            "namespace": "sre",
                            "metadata": {"severity": "sev1"},
                        },
                    }
                ]
            }
        }
        mock_cm = MagicMock()
        mock_cm.__enter__.return_value.read.return_value = json.dumps(fake_response).encode("utf-8")
        with patch("urllib.request.urlopen", return_value=mock_cm) as mock_open:
            results = client.search("429", top_k=1, namespace="sre")
            self.assertEqual(len(results), 1)
            self.assertEqual(results[0].doc_id, "kb-1")
            self.assertAlmostEqual(results[0].score, 0.0327)
            req = mock_open.call_args.args[0]
            self.assertTrue(req.full_url.endswith("/kb-prod/_search"))


if __name__ == "__main__":
    unittest.main()
