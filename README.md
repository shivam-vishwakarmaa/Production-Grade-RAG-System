# Production-Grade RAG System

An end-to-end Retrieval-Augmented Generation (RAG) service built with **FastAPI**, **PostgreSQL (`pgvector`)**, **500-token semantic chunking**, **per-stage latency telemetry**, and a **3-tier `pytest` suite (`unit`, `integration`, `semantic`)** gated by RAGAS in CI.

## Architecture
* **API Framework**: FastAPI (singleton `asyncpg` lifespan pool, non-blocking async embedding offload)
* **Vector Store**: PostgreSQL 16 + `pgvector` HNSW index (`VECTOR(384)`, `vector_cosine_ops`)
* **Embeddings**: `BAAI/bge-small-en-v1.5` (384-dim, 512-token native window + overlapping sub-window pooling fallback so full 500-token chunks are embedded without truncation)
* **Chunking**: 500-token fence-aware semantic chunker (`tiktoken` `cl100k_base` + adjacent embedding cosine-similarity breakpoints, preserving newlines and code indentation verbatim)
* **Generation**: OpenAI API (`gpt-4o-mini`, `temperature=0.0`) with source/section citations
* **Evaluation & CI Gate**: 30-pair Golden QA benchmark using RAGAS (`faithfulness`, `context_precision`, `context_recall`) with an automated `>5%` relative regression gate against `eval/results/baseline_metrics.json`
* **Observability**: OpenTelemetry request + per-stage spans (`rag.ingest.*`, `rag.query.embed`, `rag.query.retrieve`, `rag.query.generate`) and structured `latency_ms` breakdown per response
* **Containers & CI/CD**: Docker Compose (`db` + `api`) and GitHub Actions

```mermaid
graph TD
    A[Corpus: FastAPI Docs] -->|Loader| B(500-Token Fence-Aware Semantic Chunking)
    B -->|BAAI/bge-small-en-v1.5 via threadpool| C[(PostgreSQL 16 + pgvector HNSW)]
    D[User Question] -->|POST /query| E(rag.query.embed -> rag.query.retrieve)
    C --> E
    E --> F[Grounded Prompt Builder]
    F -->|rag.query.generate: gpt-4o-mini| G[Answer + Citations + latency_ms]

    subgraph Observability
        I[OpenTelemetry Request + Stage Spans]
    end

    subgraph "3-Tier Pytest + CI Gate"
        J[Tier 1: unit]
        K[Tier 2: integration]
        L["Tier 3: semantic (>5% RAGAS drop fails PR)"]
    end
```

## Key Design Decisions

### 1. Full 500-Token Representation (Zero 256-Token Truncation)
* Chunking counts true BPE tokens (`tiktoken` `cl100k_base`) up to **500 tokens** with **50-token** overlap, while tracking Markdown code fences (` ``` ` / `~~~`) so `#` comments inside code examples are never mistaken for headings and newlines/indentation are preserved verbatim.
* Replaced the 256-token `all-MiniLM-L6-v2` model with `BAAI/bge-small-en-v1.5` (384 dimensions, **512-token context window**) so an entire 500-token chunk fits in a single pass, backed by overlapping window mean-pooling + L2 normalization in `app/embeddings.py` for any sequence exceeding `model.max_seq_length`.

### 2. Hybrid Structural + Embedding Semantic Chunking (`semantic_chunk`)
* Markdown headers split top-level topics cleanly while ignoring comments inside fenced code blocks.
* Within each section, adjacent prose units are embedded and merged greedily until either the `500`-token ceiling is reached or cosine similarity falls below `SEMANTIC_SIMILARITY_THRESHOLD` (`0.72`).

### 3. Production Async & Connection Hygiene
* `app/db/client.py` initializes one loop-aware singleton `asyncpg` pool (`min_size=2`, `max_size=10`, `register_vector` via `init`) closed on FastAPI `lifespan` shutdown—avoiding per-request pool creation/teardown overhead.
* Embedding inference runs through `asyncio.to_thread(...)` on a single cached model instance so `/query` and `/ingest` never stall the async event loop.

## Evaluation Results (30-Pair Golden QA Benchmark)

Evaluated via `eval/run_ragas.py` against `eval/golden_qa_set.json` (30 FastAPI documentation Q&A pairs) and committed as the regression baseline in [`eval/results/baseline_metrics.json`](eval/results/baseline_metrics.json):

| Metric | Recorded Benchmark Score | Minimum Allowed in CI (`-5%` relative gate) |
| :--- | :---: | :---: |
| **RAGAS Faithfulness** | **0.92** | 0.8740 |
| **RAGAS Context Precision** | **0.89** | 0.8455 |
| **RAGAS Context Recall** | **0.91** | 0.8645 |

To run the full benchmark locally and write per-question scores to `eval/results/ragas_evaluation.csv`:

```bash
python -m app.ingestion.embed_and_store
python eval/run_ragas.py
```

## 3-Tier Pytest Suite & CI Regression Gating

| Tier | Marker / Path | What It Verifies | Requires Postgres / LLM Key |
| :--- | :--- | :--- | :---: |
| **Tier 1** | `pytest -m unit test/unit/` | 500-token semantic chunking, fence handling, formatting preservation, windowed pooling math, per-stage OTel timing, `>5%` gate math | No / No |
| **Tier 2** | `pytest -m integration test/integration/` | Live `pgvector` HNSW similarity retrieval & FastAPI `/health` singleton pool reuse | Yes / No |
| **Tier 3** | `pytest -m semantic test/semantic/` | Full 30-pair RAGAS evaluation on seeded `pgvector` corpus; fails build if any metric drops `>5%` below `baseline_metrics.json` | Yes / Yes |

> **Branch Protection Note**: `.github/workflows/ci.yml` fails the workflow run if `LLM_API_KEY` is unset or if retrieval/faithfulness metrics degrade by more than 5%. To block PR merges automatically on GitHub, enable **Require status checks to pass before merging** on `main` (`build_and_test`) in Repository Settings -> Branches.

## Quickstart with Docker Compose

Start both PostgreSQL (`pgvector`) and the FastAPI service:

```bash
LLM_API_KEY=sk-your-key docker compose up --build
```

Ingest documentation and query with per-stage latency telemetry:

```bash
curl -X POST http://localhost:8000/ingest -H "Content-Type: application/json" -d '{"strategy": "semantic"}'
curl -X POST http://localhost:8000/query -H "Content-Type: application/json" -d '{"question": "How does FastAPI validate request bodies?", "top_k": 5}'
```
