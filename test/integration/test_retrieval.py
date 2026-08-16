import pytest
import asyncio
from sentence_transformers import SentenceTransformer
from app.db.client import get_db_pool
from app.retrieval.retriever import retrieve_context

model = SentenceTransformer('all-MiniLM-L6-v2')

@pytest.fixture(scope="module")
def event_loop():
    loop = asyncio.get_event_loop_policy().new_event_loop()
    yield loop
    loop.close()

@pytest.mark.asyncio
async def test_retrieval_integration():
    """
    Integration test against real pgvector.
    Requires db to be up. Will ingest a small fixture and retrieve it.
    """
    pool = await get_db_pool()
    
    # 1. Clean up and insert test chunk
    fixture_content = "This is a very specific test fixture about banana pancakes."
    embedding = model.encode(fixture_content).tolist()
    
    async with pool.acquire() as conn:
        # insert test data
        await conn.execute(
            """
            INSERT INTO documents (source_path, section_title, chunk_index, chunk_strategy, content, embedding)
            VALUES ($1, $2, $3, $4, $5, $6)
            """,
            "test_fixture.md", "Test", 0, "fixed_size", fixture_content, embedding
        )
    
    # 2. Retrieve
    question = "How do you make banana pancakes?"
    results = await retrieve_context(question, top_k=1)
    
    # 3. Assert
    assert len(results) > 0
    assert "banana pancakes" in results[0].content
    
    # Clean up
    async with pool.acquire() as conn:
        await conn.execute("DELETE FROM documents WHERE source_path = 'test_fixture.md'")
    
    await pool.close()
