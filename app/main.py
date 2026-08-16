from fastapi import FastAPI
from app.config import settings

app = FastAPI(title="Production RAG System")

@app.get("/health")
async def health():
    return {"status": "ok"}
