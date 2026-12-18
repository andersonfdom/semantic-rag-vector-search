import tempfile
import unittest
from pathlib import Path

import numpy as np

from app.embeddings import LsaEmbedder
from app.retrieval import Bm25Retriever, EmbeddingRetriever, TfidfRetriever
from app.service import RagService, load_chunks
from app.vector_store import LocalVectorStore


class RagTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.chunks = load_chunks()

    def test_corpus_is_synthetic_and_complete(self):
        self.assertEqual(len(self.chunks), 12)
        self.assertTrue(all(c.source.startswith("synthetic-runbook://") for c in self.chunks))

    def test_embeddings_are_dense_normalized_vectors(self):
        embedder = LsaEmbedder(dimensions=8)
        vectors = embedder.fit_transform([c.text for c in self.chunks])
        self.assertEqual(vectors.shape, (12, 8))
        np.testing.assert_allclose(np.linalg.norm(vectors, axis=1), np.ones(12), atol=1e-8)

    def test_embedding_search_returns_citation(self):
        hits = EmbeddingRetriever(self.chunks).search("parcel late buyer not notified", top_k=3)
        self.assertEqual(len(hits), 3)
        self.assertIn("document_id", hits[0].citation())
        self.assertIn("source", hits[0].citation())

    def test_baselines_return_ranked_hits(self):
        for retriever in (Bm25Retriever(self.chunks), TfidfRetriever(self.chunks)):
            hits = retriever.search("database backup restore test", top_k=3)
            self.assertEqual(hits[0].chunk.document_id, "database-backup")

    def test_vector_store_round_trip(self):
        retriever = EmbeddingRetriever(self.chunks)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "vectors.json"
            retriever.store.save(path)
            loaded = LocalVectorStore.load(path)
        self.assertEqual(loaded.dimension, retriever.store.dimension)
        self.assertEqual(len(loaded.chunks), len(self.chunks))

    def test_ask_is_extractive_and_cited(self):
        result = RagService(self.chunks).ask("How do we prove a backup can be recovered?")
        self.assertTrue(result["answer"])
        self.assertTrue(result["citations"])
        self.assertEqual(result["citations"][0]["source"].split("://")[0], "synthetic-runbook")


if __name__ == "__main__":
    unittest.main()
