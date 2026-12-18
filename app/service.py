"""Extractive RAG service: retrieval + cited passages, no invented answer."""
from __future__ import annotations

import json
from pathlib import Path

from .retrieval import EmbeddingRetriever
from .vector_store import Chunk

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA = ROOT / "data" / "runbooks.json"


def load_chunks(path: str | Path = DEFAULT_DATA) -> list[Chunk]:
    records = json.loads(Path(path).read_text(encoding="utf-8"))
    return [
        Chunk(
            id=f"{r['id']}#chunk-1",
            document_id=r["id"],
            title=r["title"],
            source=r["source"],
            text=r["text"],
        )
        for r in records
    ]


class RagService:
    def __init__(self, chunks: list[Chunk] | None = None) -> None:
        self.chunks = chunks or load_chunks()
        self.retriever = EmbeddingRetriever(self.chunks)

    def search(self, query: str, top_k: int = 3) -> list[dict]:
        return [
            {**hit.citation(), "text": hit.chunk.text}
            for hit in self.retriever.search(query, top_k=top_k)
        ]

    def ask(self, query: str, top_k: int = 3) -> dict:
        hits = self.retriever.search(query, top_k=top_k)
        if not hits:
            return {"question": query, "answer": "No supporting passage found.", "citations": []}
        # Extractive by design: the answer is the best supporting passage,
        # never generated text without a source.
        best = hits[0]
        return {
            "question": query,
            "answer": best.chunk.text,
            "citations": [hit.citation() for hit in hits],
        }
