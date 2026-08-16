from fastapi import FastAPI, BackgroundTasks
from pydantic import BaseModel
from app.config import settings
from app.ingestion.embed_and_store import embed_and_store
from app.db.client import get_db_pool
from app.generation.generator import generate_answer
from app.telemetry import setup_telemetry

app = FastAPI(title="Production RAG System")
setup_telemetry(app)

class IngestRequest(BaseModel):
    strategy: str = "structure_aware"

@app.post("/ingest")
async def ingest_docs(request: IngestRequest):
    # Using background task for a long-running ingest
    result = await embed_and_store(strategy=request.strategy)
    return {"message": "Ingestion completed", "details": result}

class QueryRequest(BaseModel):
    question: str
    top_k: int = 5

@app.post("/query")
async def query_docs(request: QueryRequest):
    return await generate_answer(question=request.question, top_k=request.top_k)

@app.get("/health")
async def health():
    pool = await get_db_pool()
    try:
        async with pool.acquire() as conn:
            # Check DB connectivity and table state
            count = await conn.fetchval("SELECT COUNT(*) FROM documents")
            return {"status": "ok", "document_count": count}
    except Exception as e:
        return {"status": "error", "detail": str(e)}
    finally:
        await pool.close()
