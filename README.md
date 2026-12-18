# Semantic RAG Vector Search

A small, reproducible **RAG retrieval** portfolio project: dense embeddings, a local vector store, semantic search with citations, a FastAPI service, and a fixed-question evaluation comparing **BM25 vs TF-IDF vs embeddings**.

Built by **Anderson Domingos**, Senior Software Engineer. This is a public portfolio project with synthetic runbooks only — no client data, no paid API key, and no claim that this exact system ran in production.

## Recruiter snapshot

- **Problem:** operational knowledge is scattered across runbooks; keyword search misses paraphrased questions, and an AI answer without a source is a risk.
- **Solution:** embed each runbook chunk into a dense vector, store vectors locally, retrieve by cosine similarity, and return the supporting passage with citations.
- **Proof:** automated tests, a reproducible evaluation script, and honest metrics on a fixed set of 12 questions.
- **Stack:** Python, FastAPI, NumPy, TF-IDF + truncated SVD dense embeddings (LSA), local JSON vector store, optional Sentence Transformers provider, optional pgvector schema.

## Architecture

```text
synthetic runbooks (data/runbooks.json)
        |
        v
chunking (1 chunk/document in this demo)
        |
        v
embedding provider
  default: TF-IDF + truncated SVD (local, no download, no API key)
  optional: Sentence Transformers all-MiniLM-L6-v2
        |
        v
local vector store (JSON persistence, cosine search)
  optional production shape: PostgreSQL + pgvector (db/pgvector.sql)
        |
        v
FastAPI /search and /ask  ->  ranked passages + citations
```

The `/ask` endpoint is **extractive by design**: it returns the best supporting passage and citations instead of generating unsupported text. A generative LLM can be added later behind the same retrieval contract.

## Why LSA embeddings by default?

The default provider creates real dense vectors locally with TF-IDF + truncated SVD (latent semantic analysis). That makes the whole project reproducible in CI/local runs without downloading a neural model or using a paid embeddings API.

Honest scope:

- It **is** dense-vector semantic retrieval over a vector store.
- It **is not** a neural transformer embedding.
- `app/embeddings.py` includes an optional `SentenceTransformerEmbedder` with the same interface for neural embeddings when the model download is acceptable.

## Run

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
uvicorn app.main:app --reload
```

Then:

```bash
curl http://127.0.0.1:8000/health
curl "http://127.0.0.1:8000/search?q=parcel%20late%20buyer%20not%20notified"
curl -X POST http://127.0.0.1:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"question":"How do we prove a backup can be recovered?"}'
```

Example `/ask` response shape:

```json
{
  "question": "How do we prove a backup can be recovered?",
  "answer": "A backup is only valid after a restore test...",
  "citations": [
    {
      "chunk_id": "database-backup#chunk-1",
      "document_id": "database-backup",
      "title": "Database backup verification",
      "source": "synthetic-runbook://database-backup",
      "score": 0.982808
    }
  ]
}
```

## Test

Core tests use only Python + NumPy:

```bash
python -m unittest discover -s tests -v
```

Verified locally: **6 tests passed**.

## Evaluation

Fixed set: 12 synthetic runbooks and 12 paraphrased questions in `eval/questions.json`.

```bash
python -m scripts.evaluate
```

Real results obtained locally (`eval/results.json`):

| Method | Questions | Hit@1 | Hit@3 | MRR@3 |
|---|---:|---:|---:|---:|
| BM25 | 12 | 1.0000 | 1.0000 | 1.0000 |
| TF-IDF | 12 | 1.0000 | 1.0000 | 1.0000 |
| Embeddings (TF-IDF+SVD/LSA) | 12 | 1.0000 | 1.0000 | 1.0000 |

Interpretation: on this tiny, clean corpus all three methods tie. That is the honest result — embeddings did **not** beat the baselines here. The value of the project is the reproducible harness: with a larger, noisier corpus, the same script can show where dense retrieval helps or hurts before any production claim is made.

## Optional pgvector

```bash
docker compose up -d
```

`db/pgvector.sql` creates `rag_chunks` with `embedding vector(12)`, an HNSW cosine index, and the nearest-neighbour query shape. If you switch to `all-MiniLM-L6-v2`, change the column to `vector(384)`.

The pgvector path is documented/optional; the verified default path in this repository is the local JSON vector store.

## Limitations

- Synthetic corpus with 12 short documents; metrics do not generalize to production data.
- One chunk per document; real ingestion needs chunking, overlap, metadata filters and document versioning.
- Default LSA embeddings depend on corpus vocabulary/co-occurrence; unseen synonyms are weaker than neural embeddings.
- No generative LLM, authentication, multi-tenancy, or access control in this demo.
- pgvector schema is provided, but the local store is the tested default.

## Interview pitch (EN)

“I built a small RAG retrieval project to prove the full path: chunking, dense embeddings, a vector store, cosine search, citations, a FastAPI API, tests, and a fixed-question evaluation. I compared BM25, TF-IDF and embeddings honestly — on the tiny synthetic corpus they tied at Hit@1 1.0, so I do not claim embeddings won. The engineering point is measuring retrieval before adding generation, and returning cited passages instead of unsupported answers.”

## Fala de entrevista (PT)

“Eu construí um projeto pequeno de RAG para provar o caminho completo: chunking, embeddings densos, banco vetorial local, busca por cosseno, citações, API FastAPI, testes e avaliação com perguntas fixas. Comparei BM25, TF-IDF e embeddings com honestidade — no corpus sintético pequeno eles empataram em Hit@1 1.0, então não afirmo que embeddings venceram. O ponto de engenharia é medir a recuperação antes de colocar geração e devolver trechos citados, sem resposta inventada.”

## Project structure

```text
app/
  embeddings.py    TF-IDF, LSA dense embedder, optional neural embedder
  vector_store.py  local JSON vector store + cosine search + citations
  retrieval.py     BM25, TF-IDF and embedding retrievers
  service.py       extractive RAG service
  main.py          FastAPI endpoints
data/runbooks.json synthetic corpus
eval/              fixed questions + generated results
scripts/evaluate.py
tests/test_rag.py
db/pgvector.sql    optional pgvector schema
docker-compose.yml optional pgvector database
```
