"""Local vector store with JSON persistence and cosine search.

The same records map directly to the pgvector schema in db/pgvector.sql:
id, document_id, title, source, text and embedding vector(n).
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class Chunk:
    id: str
    document_id: str
    title: str
    source: str
    text: str


@dataclass(frozen=True)
class SearchHit:
    chunk: Chunk
    score: float

    def citation(self) -> dict:
        return {
            "chunk_id": self.chunk.id,
            "document_id": self.chunk.document_id,
            "title": self.chunk.title,
            "source": self.chunk.source,
            "score": round(float(self.score), 6),
        }


class LocalVectorStore:
    def __init__(self, chunks: list[Chunk], vectors: np.ndarray) -> None:
        if len(chunks) != len(vectors):
            raise ValueError("chunks and vectors must have the same length")
        self.chunks = chunks
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        self.vectors = np.asarray(vectors, dtype=float) / norms

    @property
    def dimension(self) -> int:
        return int(self.vectors.shape[1]) if self.vectors.size else 0

    def search(self, query_vector: np.ndarray, top_k: int = 3) -> list[SearchHit]:
        query = np.asarray(query_vector, dtype=float).reshape(-1)
        norm = np.linalg.norm(query)
        if norm == 0:
            return []
        scores = self.vectors @ (query / norm)
        order = np.argsort(-scores)[: max(0, top_k)]
        return [SearchHit(self.chunks[i], float(scores[i])) for i in order]

    def save(self, path: str | Path) -> None:
        payload = {
            "dimension": self.dimension,
            "records": [
                {
                    "id": chunk.id,
                    "document_id": chunk.document_id,
                    "title": chunk.title,
                    "source": chunk.source,
                    "text": chunk.text,
                    "embedding": [float(x) for x in vector],
                }
                for chunk, vector in zip(self.chunks, self.vectors, strict=True)
            ],
        }
        Path(path).write_text(json.dumps(payload, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "LocalVectorStore":
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        records = payload["records"]
        chunks = [
            Chunk(r["id"], r["document_id"], r["title"], r["source"], r["text"])
            for r in records
        ]
        vectors = np.array([r["embedding"] for r in records], dtype=float)
        return cls(chunks, vectors)
