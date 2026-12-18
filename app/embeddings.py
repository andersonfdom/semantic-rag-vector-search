"""Embedding providers.

Default provider is a reproducible, local dense embedding based on TF-IDF +
truncated SVD (latent semantic analysis). It needs no API key, no model
download and no paid service, which makes the evaluation in this repository
fully reproducible. An optional Sentence Transformers provider is included
for neural embeddings when that dependency/model is available.
"""
from __future__ import annotations

import math
import re
import unicodedata
from collections import Counter

import numpy as np

_TOKEN = re.compile(r"[a-z0-9]+")
_STOP = {
    "a", "an", "and", "are", "as", "at", "be", "by", "do", "does", "for",
    "from", "how", "in", "is", "it", "of", "on", "or", "the", "to", "what",
    "when", "where", "which", "who", "why", "with",
}


def tokenize(text: str) -> list[str]:
    normalized = unicodedata.normalize("NFKD", text.lower())
    ascii_text = "".join(c for c in normalized if not unicodedata.combining(c))
    return [t for t in _TOKEN.findall(ascii_text) if t not in _STOP and len(t) > 1]


def _normalize_rows(matrix: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return matrix / norms


class TfidfModel:
    """Small, dependency-light TF-IDF implementation used by baselines/LSA."""

    def __init__(self) -> None:
        self.vocabulary: dict[str, int] = {}
        self.idf: np.ndarray | None = None

    def fit(self, documents: list[str]) -> "TfidfModel":
        tokenized = [tokenize(d) for d in documents]
        vocab = sorted({token for doc in tokenized for token in doc})
        self.vocabulary = {token: i for i, token in enumerate(vocab)}
        df = np.zeros(len(vocab), dtype=float)
        for doc in tokenized:
            for token in set(doc):
                df[self.vocabulary[token]] += 1
        # Smoothed idf, always positive.
        self.idf = np.log((1 + len(documents)) / (1 + df)) + 1.0
        return self

    def transform(self, documents: list[str]) -> np.ndarray:
        if self.idf is None:
            raise RuntimeError("TfidfModel must be fitted before transform")
        matrix = np.zeros((len(documents), len(self.vocabulary)), dtype=float)
        for row, document in enumerate(documents):
            counts = Counter(tokenize(document))
            for token, count in counts.items():
                col = self.vocabulary.get(token)
                if col is not None:
                    matrix[row, col] = (1.0 + math.log(count)) * self.idf[col]
        return _normalize_rows(matrix)

    def fit_transform(self, documents: list[str]) -> np.ndarray:
        return self.fit(documents).transform(documents)


class LsaEmbedder:
    """Dense local embeddings: TF-IDF projected with truncated SVD.

    This is a real dense-vector representation (not a keyword score): terms
    that co-occur across runbooks are projected into shared latent dimensions.
    It is intentionally honest about scope: it is not a neural transformer.
    """

    name = "tfidf-svd-lsa"

    def __init__(self, dimensions: int = 12) -> None:
        self.dimensions = dimensions
        self.tfidf = TfidfModel()
        self.components: np.ndarray | None = None  # V_k
        self.singular_values: np.ndarray | None = None

    def fit_transform(self, documents: list[str]) -> np.ndarray:
        matrix = self.tfidf.fit_transform(documents)
        if matrix.size == 0:
            raise ValueError("cannot embed an empty corpus")
        u, singular, vt = np.linalg.svd(matrix, full_matrices=False)
        k = max(1, min(self.dimensions, len(singular)))
        self.components = vt[:k].T
        self.singular_values = singular[:k]
        # Document coordinates in latent space.
        return _normalize_rows(u[:, :k] * singular[:k])

    def transform(self, documents: list[str]) -> np.ndarray:
        if self.components is None or self.singular_values is None:
            raise RuntimeError("LsaEmbedder must be fitted before transform")
        matrix = self.tfidf.transform(documents)
        # Standard LSA fold-in for a new query/document.
        projected = matrix @ self.components / np.maximum(self.singular_values, 1e-12)
        return _normalize_rows(projected)


class SentenceTransformerEmbedder:
    """Optional neural embeddings (requires sentence-transformers + model).

    Not used by the reproducible default evaluation because the model is an
    external download. The interface matches LsaEmbedder so it can be swapped
    in without changing the vector store or API.
    """

    name = "sentence-transformers"

    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2") -> None:
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:  # pragma: no cover - optional dependency
            raise RuntimeError(
                "Install requirements-optional.txt to use neural embeddings"
            ) from exc
        self.model = SentenceTransformer(model_name)

    def fit_transform(self, documents: list[str]) -> np.ndarray:
        return self.transform(documents)

    def transform(self, documents: list[str]) -> np.ndarray:
        vectors = self.model.encode(documents, normalize_embeddings=True)
        return np.asarray(vectors, dtype=float)
