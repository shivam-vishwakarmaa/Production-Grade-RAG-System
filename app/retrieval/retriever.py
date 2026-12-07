from dataclasses import dataclass
from typing import Any

from app.config import settings
from app.db.client import get_db_pool
from app.embeddings import aembed_text
from app.telemetry import trace_stage_async


@dataclass
class RetrievedChunk:
    id: int
    content: str
    source_path: str
    section_title: str
    similarity: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "content": self.content,
            "source_path": self.source_path,
            "section_title": self.section_title,
            "similarity": self.similarity,
        }


async def retrieve_context(
    question: str,
    top_k: int = 5,
    timings: dict[str, float] | None = None,
) -> list[RetrievedChunk]:
    """
    Embed the question off the event loop and retrieve top_k chunks from pgvector
    using the shared singleton DB pool with per-stage OpenTelemetry tracing.
    """
    async with trace_stage_async(
        "rag.query.embed",
        timings=timings,
        timing_key="embed_ms",
        attributes={"embedding.model": settings.embedding_model},
    ):
        question_embedding = await aembed_text(question)

    query = """
    SELECT id, content, source_path, section_title, 1 - (embedding <=> $1::vector) AS similarity
    FROM documents
    ORDER BY embedding <=> $1::vector
    LIMIT $2;
    """

    results: list[RetrievedChunk] = []
    async with trace_stage_async(
        "rag.query.retrieve",
        timings=timings,
        timing_key="retrieve_ms",
        attributes={"retrieval.top_k": top_k},
    ) as span:
        pool = await get_db_pool()
        async with pool.acquire() as conn:
            rows = await conn.fetch(query, question_embedding, top_k)
            for row in rows:
                results.append(
                    RetrievedChunk(
                        id=row["id"],
                        content=row["content"],
                        source_path=row["source_path"],
                        section_title=row["section_title"],
                        similarity=float(row["similarity"]),
                    )
                )
        span.set_attribute("retrieval.results_count", len(results))

    return results
