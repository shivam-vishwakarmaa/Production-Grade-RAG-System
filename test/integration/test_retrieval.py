import pytest

from app.db.client import close_db_pool, get_db_pool
from app.embeddings import aembed_text
from app.retrieval.retriever import retrieve_context


@pytest.mark.integration
@pytest.mark.asyncio
async def test_retrieval_integration():
    """
    Integration test against real pgvector.
    Requires db to be up. Ingests a test fixture, retrieves it via singleton pool,
    and cleans up without tearing down pool mid-request.
    """
    pool = await get_db_pool()
    fixture_content = "This is a very specific test fixture about banana pancakes."
    embedding = await aembed_text(fixture_content)

    try:
        async with pool.acquire() as conn:
            await conn.execute(
                """
                INSERT INTO documents (source_path, section_title, chunk_index, chunk_strategy, content, embedding)
                VALUES ($1, $2, $3, $4, $5, $6)
                """,
                "test_fixture.md",
                "Test",
                0,
                "semantic",
                fixture_content,
                embedding,
            )

        question = "How do you make banana pancakes?"
        results = await retrieve_context(question, top_k=1)

        assert len(results) > 0
        assert "banana pancakes" in results[0].content
    finally:
        async with pool.acquire() as conn:
            await conn.execute("DELETE FROM documents WHERE source_path = 'test_fixture.md'")
        await close_db_pool()
