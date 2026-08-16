from app.ingestion.chunking import fixed_size_chunk, structure_aware_chunk

def test_fixed_size_chunk():
    text = " ".join([f"word{i}" for i in range(100)])
    chunks = fixed_size_chunk(text, source_path="test.md", chunk_size=40, overlap=10)
    
    # 100 words, chunk=40, overlap=10.
    # 0-40, 30-70, 60-100
    assert len(chunks) == 3
    assert len(chunks[0].content.split()) == 40
    assert len(chunks[1].content.split()) == 40
    assert len(chunks[2].content.split()) == 40
    
    assert chunks[0].chunk_index == 0
    assert chunks[1].chunk_index == 1
    assert chunks[2].chunk_index == 2
    
    # Test overlap
    chunk0_words = chunks[0].content.split()
    chunk1_words = chunks[1].content.split()
    assert chunk0_words[-10:] == chunk1_words[:10]

def test_structure_aware_chunk():
    text = """
Introduction to the doc.

# Section 1
This is section 1.

## Section 1.1
This is subsection.
"""
    chunks = structure_aware_chunk(text, source_path="test.md", max_chunk_size=40, overlap=10)
    
    assert len(chunks) == 3
    assert chunks[0].section_title == "Introduction"
    assert chunks[1].section_title == "Section 1"
    assert chunks[2].section_title == "Section 1.1"
    
    assert all(c.strategy == "structure_aware" for c in chunks)
