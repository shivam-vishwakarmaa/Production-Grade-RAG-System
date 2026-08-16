from typing import List
import re

class DocumentChunk:
    def __init__(self, content: str, source_path: str, chunk_index: int, strategy: str, section_title: str = ""):
        self.content = content
        self.source_path = source_path
        self.chunk_index = chunk_index
        self.strategy = strategy
        self.section_title = section_title

def fixed_size_chunk(text: str, source_path: str, chunk_size: int = 500, overlap: int = 50, start_index: int = 0, section_title: str = "") -> List[DocumentChunk]:
    """
    Splits text into fixed-size chunks based on approximate token counts (words).
    """
    words = text.split()
    chunks = []
    
    if not words:
        return chunks
        
    start = 0
    chunk_idx = start_index
    while start < len(words):
        end = start + chunk_size
        chunk_words = words[start:end]
        chunk_text = " ".join(chunk_words)
        
        chunks.append(DocumentChunk(
            content=chunk_text,
            source_path=source_path,
            chunk_index=chunk_idx,
            strategy="fixed_size",
            section_title=section_title
        ))
        
        if end >= len(words):
            break
            
        start += chunk_size - overlap
        chunk_idx += 1
        
    return chunks

def structure_aware_chunk(text: str, source_path: str, max_chunk_size: int = 500, overlap: int = 50) -> List[DocumentChunk]:
    """
    Splits markdown on headers first, then applies fixed_size_chunk for any sections that remain too large.
    """
    # Regex to match markdown headers like '# Header' or '## Header'
    header_pattern = re.compile(r'^(#{1,6})\s+(.*)$', re.MULTILINE)
    
    matches = list(header_pattern.finditer(text))
    
    if not matches:
        # No headers found, just use fixed_size_chunk
        chunks = fixed_size_chunk(text, source_path, max_chunk_size, overlap)
        for chunk in chunks:
            chunk.strategy = "structure_aware"
        return chunks
        
    chunks = []
    chunk_idx = 0
    
    # Text before the first header
    if matches[0].start() > 0:
        pre_text = text[:matches[0].start()].strip()
        if pre_text:
            sub_chunks = fixed_size_chunk(pre_text, source_path, max_chunk_size, overlap, start_index=chunk_idx, section_title="Introduction")
            for sc in sub_chunks:
                sc.strategy = "structure_aware"
            chunks.extend(sub_chunks)
            chunk_idx += len(sub_chunks)
            
    for i in range(len(matches)):
        match = matches[i]
        header_level = len(match.group(1))
        header_text = match.group(2).strip()
        
        start_pos = match.end()
        end_pos = matches[i+1].start() if i + 1 < len(matches) else len(text)
        
        section_content = text[start_pos:end_pos].strip()
        full_content = f"{match.group(1)} {header_text}\n\n{section_content}"
        
        if not section_content:
            continue
            
        sub_chunks = fixed_size_chunk(full_content, source_path, max_chunk_size, overlap, start_index=chunk_idx, section_title=header_text)
        for sc in sub_chunks:
            sc.strategy = "structure_aware"
            
        chunks.extend(sub_chunks)
        chunk_idx += len(sub_chunks)
        
    return chunks
