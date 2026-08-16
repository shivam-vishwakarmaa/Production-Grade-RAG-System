from typing import List

class DocumentChunk:
    def __init__(self, content: str, source_path: str, chunk_index: int, strategy: str, section_title: str = ""):
        self.content = content
        self.source_path = source_path
        self.chunk_index = chunk_index
        self.strategy = strategy
        self.section_title = section_title

def fixed_size_chunk(text: str, source_path: str, chunk_size: int = 500, overlap: int = 50) -> List[DocumentChunk]:
    """
    Splits text into fixed-size chunks based on approximate token counts (words).
    Real implementation should use a tokenizer (e.g., from transformers), 
    but for this project, word count approximation is often used if tokenizer is heavy.
    Since we have sentence-transformers, we could use its tokenizer, but split is simpler.
    """
    words = text.split()
    chunks = []
    
    if not words:
        return chunks
        
    start = 0
    chunk_idx = 0
    while start < len(words):
        end = start + chunk_size
        chunk_words = words[start:end]
        chunk_text = " ".join(chunk_words)
        
        chunks.append(DocumentChunk(
            content=chunk_text,
            source_path=source_path,
            chunk_index=chunk_idx,
            strategy="fixed_size"
        ))
        
        if end >= len(words):
            break
            
        start += chunk_size - overlap
        chunk_idx += 1
        
    return chunks
