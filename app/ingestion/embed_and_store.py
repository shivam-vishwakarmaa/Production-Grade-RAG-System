import asyncio
import hashlib
import json
import time
from typing import Any

from app.config import settings
from app.db.client import close_db_pool, get_db_pool
from app.embeddings import aembed_texts
from app.ingestion.chunking import (
    DocumentChunk,
    fixed_size_chunk,
    semantic_chunk,
    structure_aware_chunk,
)
from app.ingestion.loader import load_corpus
from app.telemetry import trace_stage_async


def get_content_hash(content: str) -> str:
    return hashlib.sha256(content.encode("utf-8")).hexdigest()


def _chunk_corpus_docs(docs, strategy: str) -> list[DocumentChunk]:
    all_chunks: list[DocumentChunk] = []
    for doc_path in docs:
        with open(doc_path, "r", encoding="utf-8") as f:
            content = f.read()

        if strategy == "semantic":
            chunks = semantic_chunk(content, str(doc_path))
        elif strategy == "structure_aware":
            chunks = structure_aware_chunk(
                content,
                str(doc_path),
                max_chunk_size=settings.chunk_size_tokens,
                overlap=settings.chunk_overlap_tokens,
            )
        else:
            chunks = fixed_size_chunk(
                content,
                str(doc_path),
                chunk_size=settings.chunk_size_tokens,
                overlap=settings.chunk_overlap_tokens,
            )
        all_chunks.extend(chunks)
    return all_chunks


async def embed_and_store(
    strategy: str = "semantic",
    batch_size: int = 64,
) -> dict[str, Any]:
    """
    Ingest corpus, chunk it, embed new chunks asynchronously, and store in pgvector.
    Uses SHA-256 content hashing for idempotency and records per-stage latency.
    """
    timings: dict[str, float] = {}
    total_start = time.perf_counter()

    async with trace_stage_async(
        "rag.ingest",
        attributes={"ingest.strategy": strategy},
    ):
        async with trace_stage_async(
            "rag.ingest.load",
            timings=timings,
            timing_key="load_ms",
        ) as span:
            docs = await asyncio.to_thread(load_corpus)
            span.set_attribute("ingest.docs_count", len(docs))

        async with trace_stage_async(
            "rag.ingest.chunk",
            timings=timings,
            timing_key="chunk_ms",
            attributes={"ingest.strategy": strategy},
        ) as span:
            all_chunks = await asyncio.to_thread(_chunk_corpus_docs, docs, strategy)
            span.set_attribute("ingest.chunks_count", len(all_chunks))

        chunks_processed = len(all_chunks)
        chunks_inserted = 0

        pool = await get_db_pool()
        async with pool.acquire() as conn:
            existing_rows = await conn.fetch(
                "SELECT metadata->>'content_hash' AS content_hash "
                "FROM documents WHERE metadata ? 'content_hash'"
            )
            existing_hashes = {row["content_hash"] for row in existing_rows}

            pending: list[tuple[DocumentChunk, str]] = []
            seen_in_run: set[str] = set()
            for chunk in all_chunks:
                ch = get_content_hash(chunk.content)
                if ch in existing_hashes or ch in seen_in_run:
                    continue
                seen_in_run.add(ch)
                pending.append((chunk, ch))

            embed_ms_total = 0.0
            store_ms_total = 0.0

            for start in range(0, len(pending), batch_size):
                batch = pending[start : start + batch_size]
                batch_texts = [item[0].content for item in batch]

                async with trace_stage_async(
                    "rag.ingest.embed",
                    attributes={
                        "embedding.model": settings.embedding_model,
                        "embedding.batch_size": len(batch),
                    },
                ) as span:
                    t_emb = time.perf_counter()
                    embeddings = await aembed_texts(batch_texts)
                    dt_emb = (time.perf_counter() - t_emb) * 1000.0
                    embed_ms_total += dt_emb
                    span.set_attribute("latency_ms", round(dt_emb, 2))

                async with trace_stage_async(
                    "rag.ingest.store",
                    attributes={"db.batch_size": len(batch)},
                ) as span:
                    t_db = time.perf_counter()
                    records = [
                        (
                            chunk.source_path,
                            chunk.section_title,
                            chunk.chunk_index,
                            chunk.strategy,
                            chunk.content,
                            embedding,
                            json.dumps(
                                {
                                    "content_hash": ch,
                                    "token_count": chunk.token_count,
                                }
                            ),
                        )
                        for (chunk, ch), embedding in zip(batch, embeddings)
                    ]
                    await conn.executemany(
                        """
                        INSERT INTO documents
                        (source_path, section_title, chunk_index, chunk_strategy, content, embedding, metadata)
                        VALUES ($1, $2, $3, $4, $5, $6, $7)
                        """,
                        records,
                    )
                    dt_db = (time.perf_counter() - t_db) * 1000.0
                    store_ms_total += dt_db
                    span.set_attribute("latency_ms", round(dt_db, 2))
                    chunks_inserted += len(batch)

            timings["embed_ms"] = round(embed_ms_total, 2)
            timings["store_ms"] = round(store_ms_total, 2)

    timings["total_ms"] = round((time.perf_counter() - total_start) * 1000.0, 2)
    return {
        "processed": chunks_processed,
        "inserted": chunks_inserted,
        "latency_ms": timings,
    }


async def _cli_main() -> None:
    try:
        result = await embed_and_store(strategy="semantic")
        print(json.dumps(result, indent=2))
    finally:
        await close_db_pool()


if __name__ == "__main__":
    asyncio.run(_cli_main())
