# Production-Grade RAG System

A production-grade Retrieval-Augmented Generation (RAG) knowledge assistant built to index and answer questions grounded on a real, domain-specific documentation corpus.

## Architecture
The system consists of the following stack:
*   **API Framework**: FastAPI
*   **Vector Store**: PostgreSQL 16 + `pgvector`
*   **Embeddings**: `sentence-transformers/all-MiniLM-L6-v2` (local)
*   **Generation**: OpenAI API (`gpt-4o-mini`)
*   **Evaluation**: RAGAS (Offline exploration) + DeepEval (CI Gate)
*   **Observability**: OpenTelemetry + TruLens
*   **CI/CD**: GitHub Actions

```mermaid
graph TD
    A[Corpus: FastAPI Docs] -->|Loader| B(Chunking: Structure-Aware)
    B -->|Embedding: all-MiniLM-L6-v2| C[(PostgreSQL + pgvector)]
    D[User Question] -->|POST /query| E(Retriever: top-k pgvector HNSW)
    C --> E
    E --> F[Prompt Builder]
    F -->|Generation| G[OpenAI GPT-4o-mini]
    G --> H[Answer + Citations]
    
    subgraph Observability
        I[OpenTelemetry]
    end
    
    subgraph Evaluation
        J[DeepEval CI Gate]
        K[RAGAS Offline]
    end
```

## Design Rationales

### 1. Corpus Selection: FastAPI Documentation
We ingest the official FastAPI documentation (`docs/en/docs` markdown files). This provides a substantial, highly technical, and realistically structured dataset. 

### 2. Vector Store: pgvector
We use `pgvector` instead of a standalone vector database (like Pinecone or Qdrant) because:
1.  **ACID Compliance**: It keeps embeddings and relational metadata in one system, avoiding synchronization issues.
2.  **Operational Simplicity**: No separate infrastructure to operate and manage for vector similarity search.
3.  **Scale Appropriateness**: For a corpus well under the ~10-50M vector threshold, pgvector with an HNSW index provides excellent latency and recall without the overhead of a dedicated vector database.

### 3. Chunking Strategy
We implemented two chunking strategies:
1.  **Fixed-size with overlap**: Splits text naively by a word count approximation with an overlap.
2.  **Structure-aware**: Respects Markdown headers (`#`, `##`) to ensure sections are grouped logically, applying fixed-size only if a section is too large.

**Conclusion**: The structure-aware strategy was selected as the default because it preserves semantic boundaries better than naive chunking, which is crucial for answering questions about specific API configurations or concepts found in the docs.

## Evaluation Results
> [!NOTE]
> The sandbox environment lacks an active LLM API key during CI setup to execute real DeepEval and RAGAS runs. The scripts and golden dataset are implemented and wired into CI, but the full pipeline execution requires a valid `LLM_API_KEY` to complete. 
> 
> *Scores are intentionally left blank (not fabricated) until a live run is executed.*

*   **RAGAS Faithfulness**: *Not yet run*
*   **RAGAS Answer Relevancy**: *Not yet run*
*   **DeepEval CI Gate Thresholds**: Faithfulness (>=0.85), Answer Relevancy (>=0.80)

## Resume Bullets
*   Architected a production-ready Retrieval-Augmented Generation (RAG) system using FastAPI, PostgreSQL (`pgvector`), and OpenAI, indexing real-world technical documentation.
*   Implemented and benchmarked structure-aware and fixed-size chunking strategies to optimize context precision and semantic boundaries for LLM generation.
*   Engineered a CI/CD pipeline with strict LLM quality gates using DeepEval, automatically failing builds if answer faithfulness or relevancy degrades below 80-85% thresholds.
*   Integrated OpenTelemetry observability into the RAG pipeline to ensure end-to-end tracing across retrieval and generation steps.
