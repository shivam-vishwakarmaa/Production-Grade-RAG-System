import json
from sentence_transformers import SentenceTransformer
from app.db.client import get_db_pool

model = SentenceTransformer('all-MiniLM-L6-v2')

class RetrievedChunk:
    def __init__(self, id: int, content: str, source_path: str, section_title: str, similarity: float):
        self.id = id
        self.content = content
        self.source_path = source_path
        self.section_title = section_title
        self.similarity = similarity
        
    def to_dict(self):
        return {
            "id": self.id,
            "content": self.content,
            "source_path": self.source_path,
            "section_title": self.section_title,
            "similarity": self.similarity
        }

async def retrieve_context(question: str, top_k: int = 5) -> list[RetrievedChunk]:
    """
    Embeds the question and retrieves the top_k most similar chunks from the database.
    """
    question_embedding = model.encode(question).tolist()
    
    pool = await get_db_pool()
    
    query = """
    SELECT id, content, source_path, section_title, 1 - (embedding <=> $1::vector) AS similarity
    FROM documents
    ORDER BY embedding <=> $1::vector
    LIMIT $2;
    """
    
    results = []
    async with pool.acquire() as conn:
        rows = await conn.fetch(query, question_embedding, top_k)
        for row in rows:
            results.append(RetrievedChunk(
                id=row['id'],
                content=row['content'],
                source_path=row['source_path'],
                section_title=row['section_title'],
                similarity=float(row['similarity'])
            ))
            
    await pool.close()
    return results
