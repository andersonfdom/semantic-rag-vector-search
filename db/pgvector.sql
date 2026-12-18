-- Optional production-shaped storage. The default demo uses the local JSON
-- vector store so tests/evaluation run without Postgres or a paid service.
-- Dimension 12 matches the default LSA embedder in app/retrieval.py.
-- If you switch to all-MiniLM-L6-v2, change vector(12) to vector(384).
CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS rag_chunks (
    id TEXT PRIMARY KEY,
    document_id TEXT NOT NULL,
    title TEXT NOT NULL,
    source TEXT NOT NULL,
    text TEXT NOT NULL,
    embedding vector(12) NOT NULL
);

CREATE INDEX IF NOT EXISTS rag_chunks_embedding_cosine_idx
    ON rag_chunks USING hnsw (embedding vector_cosine_ops);

-- Cosine nearest-neighbour query shape:
-- SELECT id, document_id, title, source, text,
--        1 - (embedding <=> $1::vector) AS score
-- FROM rag_chunks
-- ORDER BY embedding <=> $1::vector
-- LIMIT $2;
