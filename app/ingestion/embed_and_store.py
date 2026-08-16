import hashlib
import json
from sentence_transformers import SentenceTransformer
from app.db.client import get_db_pool
from app.ingestion.loader import load_corpus
from app.ingestion.chunking import fixed_size_chunk, structure_aware_chunk

# Load model globally to avoid reloading
model = SentenceTransformer('all-MiniLM-L6-v2')

def get_content_hash(content: str) -> str:
    return hashlib.sha256(content.encode('utf-8')).hexdigest()

async def embed_and_store(strategy: str = "structure_aware"):
    """
    Ingests corpus, chunks it, embeds it, and stores it in pgvector.
    Uses content hashing to ensure idempotency.
    """
    docs = load_corpus()
    pool = await get_db_pool()
    
    chunks_processed = 0
    chunks_inserted = 0
    
    async with pool.acquire() as conn:
        for doc_path in docs:
            with open(doc_path, 'r', encoding='utf-8') as f:
                content = f.read()
                
            if strategy == "structure_aware":
                chunks = structure_aware_chunk(content, str(doc_path))
            else:
                chunks = fixed_size_chunk(content, str(doc_path))
                
            for chunk in chunks:
                chunks_processed += 1
                content_hash = get_content_hash(chunk.content)
                metadata = {"content_hash": content_hash}
                
                # Check if hash already exists to be idempotent
                exists = await conn.fetchval(
                    "SELECT 1 FROM documents WHERE metadata->>'content_hash' = $1 LIMIT 1",
                    content_hash
                )
                if exists:
                    continue
                    
                embedding = model.encode(chunk.content).tolist()
                
                await conn.execute(
                    """
                    INSERT INTO documents 
                    (source_path, section_title, chunk_index, chunk_strategy, content, embedding, metadata)
                    VALUES ($1, $2, $3, $4, $5, $6, $7)
                    """,
                    chunk.source_path,
                    chunk.section_title,
                    chunk.chunk_index,
                    chunk.strategy,
                    chunk.content,
                    embedding,
                    json.dumps(metadata)
                )
                chunks_inserted += 1
                
    await pool.close()
    return {"processed": chunks_processed, "inserted": chunks_inserted}
