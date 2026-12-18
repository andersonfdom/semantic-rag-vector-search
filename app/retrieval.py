"""Retrieval baselines and the embedding retriever used in evaluation."""
from __future__ import annotations

import math
from collections import Counter

import numpy as np

from .embeddings import LsaEmbedder, TfidfModel, tokenize
from .vector_store import Chunk, LocalVectorStore, SearchHit


def _rank(chunks: list[Chunk], scores: np.ndarray, top_k: int) -> list[SearchHit]:
    order = np.argsort(-scores)[:top_k]
    return [SearchHit(chunks[i], float(scores[i])) for i in order]


class Bm25Retriever:
    name = "bm25"

    def __init__(self, chunks: list[Chunk], k1: float = 1.5, b: float = 0.75) -> None:
        self.chunks = chunks
        self.k1, self.b = k1, b
        self.tokenized = [tokenize(c.text) for c in chunks]
        self.avg_len = sum(len(d) for d in self.tokenized) / max(1, len(chunks))
        df: Counter[str] = Counter()
        for doc in self.tokenized:
            df.update(set(doc))
        n = len(chunks)
        self.idf = {
            term: math.log(1 + (n - count + 0.5) / (count + 0.5))
            for term, count in df.items()
        }

    def search(self, query: str, top_k: int = 3) -> list[SearchHit]:
        query_terms = tokenize(query)
        scores = np.zeros(len(self.chunks), dtype=float)
        for i, doc in enumerate(self.tokenized):
            counts = Counter(doc)
            length_norm = 1 - self.b + self.b * (len(doc) / self.avg_len if self.avg_len else 1)
            for term in query_terms:
                freq = counts.get(term, 0)
                if freq:
                    scores[i] += self.idf.get(term, 0.0) * (
                        freq * (self.k1 + 1) / (freq + self.k1 * length_norm)
                    )
        return _rank(self.chunks, scores, top_k)


class TfidfRetriever:
    name = "tfidf"

    def __init__(self, chunks: list[Chunk]) -> None:
        self.chunks = chunks
        self.model = TfidfModel()
        self.matrix = self.model.fit_transform([c.text for c in chunks])

    def search(self, query: str, top_k: int = 3) -> list[SearchHit]:
        vector = self.model.transform([query])[0]
        return _rank(self.chunks, self.matrix @ vector, top_k)


class EmbeddingRetriever:
    """Dense-vector retrieval over the local vector store."""

    name = "embeddings-lsa"

    def __init__(self, chunks: list[Chunk], dimensions: int = 12) -> None:
        self.chunks = chunks
        self.embedder = LsaEmbedder(dimensions=dimensions)
        vectors = self.embedder.fit_transform([c.text for c in chunks])
        self.store = LocalVectorStore(chunks, vectors)

    def search(self, query: str, top_k: int = 3) -> list[SearchHit]:
        vector = self.embedder.transform([query])[0]
        return self.store.search(vector, top_k=top_k)
