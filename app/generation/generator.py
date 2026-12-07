import os
import time
from typing import Any

from openai import AsyncOpenAI

from app.config import settings
from app.retrieval.retriever import retrieve_context
from app.telemetry import trace_stage_async

_client: AsyncOpenAI | None = None


def get_llm_client() -> AsyncOpenAI:
    global _client
    if _client is None:
        api_key = settings.llm_api_key or os.environ.get("OPENAI_API_KEY", "")
        _client = AsyncOpenAI(
            api_key=api_key,
            base_url=settings.llm_base_url,
        )
    return _client


async def generate_answer(question: str, top_k: int = 5) -> dict[str, Any]:
    """
    Retrieve grounded context and generate an answer with per-stage latency telemetry.
    """
    timings: dict[str, float] = {}
    total_start = time.perf_counter()

    async with trace_stage_async(
        "rag.query",
        attributes={"rag.top_k": top_k},
    ):
        retrieved_chunks = await retrieve_context(
            question, top_k=top_k, timings=timings
        )

        if not retrieved_chunks:
            timings["generate_ms"] = 0.0
            timings["total_ms"] = round((time.perf_counter() - total_start) * 1000.0, 2)
            return {
                "answer": "I don't have enough context in my documents to answer that question.",
                "sources": [],
                "context_used": [],
                "latency_ms": timings,
            }

        context_text = "\n\n---\n\n".join(
            [
                f"Source: {chunk.source_path} | Section: {chunk.section_title}\n{chunk.content}"
                for chunk in retrieved_chunks
            ]
        )

        prompt = f"""You are a helpful knowledge assistant. Use the following context to answer the user's question.

Context:
{context_text}

Question: {question}

Answer only from the provided context. Say so explicitly if the context doesn't contain the answer — do not guess."""

        async with trace_stage_async(
            "rag.query.generate",
            timings=timings,
            timing_key="generate_ms",
            attributes={"llm.model": settings.llm_model, "llm.temperature": 0.0},
        ) as span:
            client = get_llm_client()
            response = await client.chat.completions.create(
                model=settings.llm_model,
                messages=[
                    {"role": "system", "content": "You are a helpful knowledge assistant."},
                    {"role": "user", "content": prompt},
                ],
                temperature=0.0,
            )
            answer = response.choices[0].message.content or ""
            usage = getattr(response, "usage", None)
            if usage is not None:
                span.set_attribute("llm.prompt_tokens", getattr(usage, "prompt_tokens", 0))
                span.set_attribute(
                    "llm.completion_tokens", getattr(usage, "completion_tokens", 0)
                )

    timings["total_ms"] = round((time.perf_counter() - total_start) * 1000.0, 2)
    return {
        "answer": answer,
        "sources": [chunk.to_dict() for chunk in retrieved_chunks],
        "context_used": [chunk.content for chunk in retrieved_chunks],
        "latency_ms": timings,
    }
