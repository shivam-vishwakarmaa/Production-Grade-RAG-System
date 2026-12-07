from contextlib import asynccontextmanager

from fastapi import FastAPI
from pydantic import BaseModel, Field

from app.db.client import close_db_pool, get_db_pool
from app.generation.generator import generate_answer
from app.ingestion.embed_and_store import embed_and_store
from app.telemetry import setup_telemetry


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Pool is acquired lazily on first DB call so offline unit/OpenAPI tests don't require Postgres;
    # any initialized singleton pool is closed cleanly here on application shutdown.
    yield
    await close_db_pool()


app = FastAPI(title="Production RAG System", lifespan=lifespan)
setup_telemetry(app)


class IngestRequest(BaseModel):
    strategy: str = "semantic"


class QueryRequest(BaseModel):
    question: str
    top_k: int = Field(default=5, ge=1, le=20)


@app.post("/ingest")
async def ingest_docs(request: IngestRequest):
    result = await embed_and_store(strategy=request.strategy)
    return {"message": "Ingestion completed", "details": result}


@app.post("/query")
async def query_docs(request: QueryRequest):
    return await generate_answer(question=request.question, top_k=request.top_k)


@app.get("/health")
async def health():
    try:
        pool = await get_db_pool()
        async with pool.acquire() as conn:
            count = await conn.fetchval("SELECT COUNT(*) FROM documents")
        return {"status": "ok", "document_count": count}
    except Exception as e:
        return {"status": "error", "detail": str(e)}
