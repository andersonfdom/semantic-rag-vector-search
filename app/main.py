"""FastAPI entrypoint. Run: uvicorn app.main:app --reload"""
from __future__ import annotations

from fastapi import FastAPI, Query
from pydantic import BaseModel, Field

from .service import RagService

app = FastAPI(title="Semantic RAG Vector Search", version="1.0.0")
service = RagService()


class AskRequest(BaseModel):
    question: str = Field(min_length=3)
    top_k: int = Field(default=3, ge=1, le=10)


@app.get("/health")
def health() -> dict:
    return {
        "status": "ok",
        "documents": len(service.chunks),
        "embedding_provider": service.retriever.embedder.name,
        "vector_dimension": service.retriever.store.dimension,
    }


@app.get("/search")
def search(q: str = Query(min_length=3), top_k: int = Query(default=3, ge=1, le=10)) -> dict:
    return {"query": q, "results": service.search(q, top_k=top_k)}


@app.post("/ask")
def ask(request: AskRequest) -> dict:
    return service.ask(request.question, top_k=request.top_k)
