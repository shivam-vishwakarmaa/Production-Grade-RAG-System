import pytest

from app.ingestion.chunking import (
    count_tokens,
    fixed_size_chunk,
    semantic_chunk,
    structure_aware_chunk,
)


@pytest.mark.unit
def test_fixed_size_chunk_token_limits_and_overlap():
    text = " ".join(["alpha"] * 100)
    chunks = fixed_size_chunk(text, source_path="test.md", chunk_size=40, overlap=10)

    assert len(chunks) >= 3
    assert all(count_tokens(c.content) <= 40 for c in chunks)
    assert [c.chunk_index for c in chunks] == list(range(len(chunks)))
    assert all(c.strategy == "fixed_size" for c in chunks)


@pytest.mark.unit
def test_chunking_preserves_newlines_and_code_indentation():
    md = (
        "# API Handler\n\n"
        "Paragraph one.\n\n"
        "```python\n"
        "def handler(item_id: int):\n"
        "    if item_id > 0:\n"
        "        return {'id': item_id}\n"
        "```\n"
    )
    for chunks in (
        fixed_size_chunk(md, source_path="code.md", chunk_size=500, overlap=50),
        structure_aware_chunk(md, source_path="code.md", max_chunk_size=500, overlap=50),
        semantic_chunk(
            md,
            source_path="code.md",
            max_chunk_size=500,
            overlap=50,
            embed_fn=lambda texts: [[1.0, 0.0] for _ in texts],
        ),
    ):
        assert len(chunks) == 1
        assert "\n    if item_id > 0:\n        return {'id': item_id}" in chunks[0].content
        assert "Paragraph one.\n\n```python" in chunks[0].content


@pytest.mark.unit
def test_structure_aware_ignores_python_comments_in_code_blocks():
    text = (
        "# Real Heading\n\n"
        "Intro text.\n\n"
        "```python\n"
        "# Import FastAPI\n"
        "from fastapi import FastAPI\n\n"
        "## Create app instance\n"
        "app = FastAPI()\n"
        "```\n\n"
        "## Second Real Heading\n"
        "Closing section text.\n"
    )
    chunks = structure_aware_chunk(
        text, source_path="docs.md", max_chunk_size=500, overlap=50
    )

    assert len(chunks) == 2
    assert chunks[0].section_title == "Real Heading"
    assert "# Import FastAPI" in chunks[0].content
    assert "## Create app instance" in chunks[0].content
    assert chunks[1].section_title == "Second Real Heading"
    assert all(c.strategy == "structure_aware" for c in chunks)


@pytest.mark.unit
def test_structure_aware_intro_before_first_heading():
    text = (
        "Introduction to the doc.\n\n"
        "# Section 1\n"
        "This is section 1.\n\n"
        "## Section 1.1\n"
        "This is subsection.\n"
    )
    chunks = structure_aware_chunk(
        text, source_path="test.md", max_chunk_size=40, overlap=10
    )

    assert len(chunks) == 3
    assert chunks[0].section_title == "Introduction"
    assert chunks[1].section_title == "Section 1"
    assert chunks[2].section_title == "Section 1.1"


@pytest.mark.unit
def test_semantic_chunk_splits_on_topic_shift():
    md = (
        "# Architecture Notes\n\n"
        + " ".join(["routing"] * 25)
        + ". "
        + " ".join(["routing"] * 25)
        + ".\n\n"
        + " ".join(["pgvector"] * 25)
        + ". "
        + " ".join(["pgvector"] * 25)
        + "."
    )

    def topic_embedder(units):
        vecs = []
        for u in units:
            if "routing" in u:
                vecs.append([1.0, 0.0, 0.0])
            else:
                vecs.append([0.0, 1.0, 0.0])
        return vecs

    chunks = semantic_chunk(
        md,
        source_path="arch.md",
        max_chunk_size=500,
        overlap=50,
        similarity_threshold=0.72,
        min_chunk_size=30,
        embed_fn=topic_embedder,
    )

    assert len(chunks) == 2
    assert "routing" in chunks[0].content and "pgvector" not in chunks[0].content
    assert "pgvector" in chunks[1].content
    assert all(c.strategy == "semantic" for c in chunks)
    assert all(c.section_title == "Architecture Notes" for c in chunks)


@pytest.mark.unit
def test_semantic_chunk_respects_500_token_cap_on_cohesive_text():
    long_prose = "\n\n".join(
        [" ".join(["fastapi"] * 90) + "." for _ in range(8)]
    )

    chunks = semantic_chunk(
        f"# Guide\n\n{long_prose}",
        source_path="guide.md",
        max_chunk_size=500,
        overlap=50,
        similarity_threshold=0.72,
        embed_fn=lambda units: [[1.0, 0.0] for _ in units],
    )

    assert len(chunks) >= 2
    assert all(count_tokens(c.content) <= 500 for c in chunks)
    assert all(c.token_count == count_tokens(c.content) for c in chunks)
