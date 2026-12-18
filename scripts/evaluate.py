"""Compare BM25, TF-IDF and dense embeddings on fixed questions.

Usage: python -m scripts.evaluate
"""
from __future__ import annotations

import json
from pathlib import Path

from app.retrieval import Bm25Retriever, EmbeddingRetriever, TfidfRetriever
from app.service import load_chunks

ROOT = Path(__file__).resolve().parents[1]


def evaluate(retriever, questions: list[dict]) -> dict:
    hit1 = hit3 = reciprocal = 0.0
    rows = []
    for item in questions:
        hits = retriever.search(item["question"], top_k=3)
        ids = [hit.chunk.document_id for hit in hits]
        expected = item["expected_document_id"]
        rank = ids.index(expected) + 1 if expected in ids else None
        hit1 += rank == 1
        hit3 += rank is not None
        reciprocal += 1 / rank if rank else 0
        rows.append({"question": item["question"], "expected": expected, "top3": ids, "rank": rank})
    n = len(questions)
    return {
        "method": retriever.name,
        "questions": n,
        "hit_at_1": round(hit1 / n, 4),
        "hit_at_3": round(hit3 / n, 4),
        "mrr_at_3": round(reciprocal / n, 4),
        "rows": rows,
    }


def main() -> None:
    chunks = load_chunks()
    questions = json.loads((ROOT / "eval" / "questions.json").read_text(encoding="utf-8"))
    retrievers = [Bm25Retriever(chunks), TfidfRetriever(chunks), EmbeddingRetriever(chunks)]
    results = [evaluate(retriever, questions) for retriever in retrievers]
    print(json.dumps([{k: v for k, v in r.items() if k != "rows"} for r in results], indent=2))
    (ROOT / "eval" / "results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
