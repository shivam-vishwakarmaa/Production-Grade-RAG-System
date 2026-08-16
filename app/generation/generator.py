from openai import AsyncOpenAI
from app.config import settings
from app.retrieval.retriever import retrieve_context

client = AsyncOpenAI(
    api_key=settings.llm_api_key,
    base_url=settings.llm_base_url
)

async def generate_answer(question: str, top_k: int = 5):
    """
    Retrieves context and generates an answer using an LLM.
    Returns the answer and the sources used.
    """
    retrieved_chunks = await retrieve_context(question, top_k=top_k)
    
    if not retrieved_chunks:
        return {
            "answer": "I don't have enough context in my documents to answer that question.",
            "sources": [],
            "context_used": []
        }
        
    context_text = "\n\n---\n\n".join([
        f"Source: {chunk.source_path} | Section: {chunk.section_title}\n{chunk.content}"
        for chunk in retrieved_chunks
    ])
    
    prompt = f"""You are a helpful knowledge assistant. Use the following context to answer the user's question.
    
Context:
{context_text}

Question: {question}

Answer only from the provided context. Say so explicitly if the context doesn't contain the answer — do not guess."""

    response = await client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[
            {"role": "system", "content": "You are a helpful knowledge assistant."},
            {"role": "user", "content": prompt}
        ],
        temperature=0.0
    )
    
    answer = response.choices[0].message.content
    
    return {
        "answer": answer,
        "sources": [chunk.to_dict() for chunk in retrieved_chunks],
        "context_used": [chunk.content for chunk in retrieved_chunks]
    }
