import math
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass

from app.config import settings

try:
    import tiktoken

    _ENCODING = tiktoken.get_encoding("cl100k_base")
except Exception:  # pragma: no cover - fallback when tiktoken is not installed
    _ENCODING = None

_FALLBACK_TOKEN_RE = re.compile(r"\n+| +|\t+|[^\s\w]+|[A-Za-z0-9_]{1,8}")
_FENCE_OPEN_RE = re.compile(r"^\s{0,3}(`{3,}|~{3,})")
_HEADER_RE = re.compile(r"^\s{0,3}(#{1,6})\s+(.+?)(?:\s+#+\s*)?$")
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])([ \t]+)(?=[A-Z0-9`*_(\"'\[])")


@dataclass
class DocumentChunk:
    content: str
    source_path: str
    chunk_index: int
    strategy: str
    section_title: str = ""
    token_count: int = 0


def count_tokens(text: str) -> int:
    """Count BPE tokens (cl100k_base when installed, deterministic subword fallback otherwise)."""
    if not text:
        return 0
    if _ENCODING is not None:
        return len(_ENCODING.encode(text, disallowed_special=()))
    return len(_FALLBACK_TOKEN_RE.findall(text))


def _tokenize_lossless(text: str) -> list[int] | list[str]:
    if _ENCODING is not None:
        return _ENCODING.encode(text, disallowed_special=())
    return _FALLBACK_TOKEN_RE.findall(text)


def _decode_lossless(tokens: Sequence[int] | Sequence[str]) -> str:
    if not tokens:
        return ""
    if _ENCODING is not None:
        return _ENCODING.decode(list(tokens))  # type: ignore[arg-type]
    return "".join(tokens)  # type: ignore[arg-type]


def _cosine_similarity(a: Sequence[float], b: Sequence[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(y * y for y in b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)


def _default_embed_texts(texts: Sequence[str]) -> list[list[float]]:
    from app.embeddings import embed_texts

    return embed_texts(texts)


def _split_oversized_text(
    text: str,
    chunk_size: int = 500,
    overlap: int = 50,
) -> list[str]:
    """
    Split text by real tokens without flattening newlines or indentation.
    Prefers line boundaries first and falls back to lossless token slicing
    only when a single line exceeds chunk_size tokens.
    """
    clean = text.strip("\r\n")
    if not clean:
        return []
    if count_tokens(clean) <= chunk_size:
        return [clean]

    safe_overlap = max(0, min(overlap, chunk_size - 1))
    lines = text.splitlines(keepends=True)

    atomic_pieces: list[str] = []
    for line in lines:
        if count_tokens(line) <= chunk_size:
            atomic_pieces.append(line)
        else:
            toks = _tokenize_lossless(line)
            step = max(1, chunk_size - safe_overlap)
            start = 0
            while start < len(toks):
                end = start + chunk_size
                piece = _decode_lossless(toks[start:end])
                if piece:
                    atomic_pieces.append(piece)
                if end >= len(toks):
                    break
                start += step

    segments: list[str] = []
    current: list[str] = []
    current_tokens = 0

    for piece in atomic_pieces:
        piece_tokens = count_tokens(piece)
        if current and current_tokens + piece_tokens > chunk_size:
            flushed = "".join(current).strip("\r\n")
            if flushed:
                segments.append(flushed)

            # Retain trailing pieces up to safe_overlap tokens while fitting the new piece
            overlap_pieces: list[str] = []
            overlap_tokens = 0
            if safe_overlap > 0:
                for prev in reversed(current):
                    prev_tok = count_tokens(prev)
                    if overlap_tokens + prev_tok > safe_overlap:
                        break
                    if overlap_tokens + prev_tok + piece_tokens > chunk_size:
                        break
                    overlap_pieces.insert(0, prev)
                    overlap_tokens += prev_tok

            current = overlap_pieces + [piece]
            current_tokens = overlap_tokens + piece_tokens
        else:
            current.append(piece)
            current_tokens += piece_tokens

    if current:
        flushed = "".join(current).strip("\r\n")
        if flushed:
            segments.append(flushed)

    return segments


def fixed_size_chunk(
    text: str,
    source_path: str,
    chunk_size: int = 500,
    overlap: int = 50,
    start_index: int = 0,
    section_title: str = "",
) -> list[DocumentChunk]:
    """Split text into token-bounded chunks while preserving newlines and code indentation."""
    pieces = _split_oversized_text(text, chunk_size=chunk_size, overlap=overlap)
    return [
        DocumentChunk(
            content=piece,
            source_path=source_path,
            chunk_index=start_index + idx,
            strategy="fixed_size",
            section_title=section_title,
            token_count=count_tokens(piece),
        )
        for idx, piece in enumerate(pieces)
    ]


def _is_closing_fence(line: str, fence_char: str, fence_len: int) -> bool:
    stripped = line.rstrip("\r\n")
    pattern = re.compile(rf"^\s{{0,3}}{re.escape(fence_char)}{{{fence_len},}}\s*$")
    return bool(pattern.match(stripped))


def _split_markdown_sections(text: str) -> list[tuple[str, str]]:
    """
    Split Markdown into (section_title, section_text) sections while ignoring
    '#' lines inside fenced code blocks (``` or ~~~) and preserving formatting.
    """
    lines = text.splitlines(keepends=True)
    if not lines:
        return []

    sections: list[tuple[str, list[str]]] = []
    current_title = "Introduction"
    current_lines: list[str] = []
    in_fence = False
    fence_char = ""
    fence_len = 0

    for line in lines:
        stripped = line.rstrip("\r\n")
        if in_fence:
            current_lines.append(line)
            if _is_closing_fence(line, fence_char, fence_len):
                in_fence = False
            continue

        fence_match = _FENCE_OPEN_RE.match(stripped)
        if fence_match:
            in_fence = True
            marker = fence_match.group(1)
            fence_char = marker[0]
            fence_len = len(marker)
            current_lines.append(line)
            continue

        header_match = _HEADER_RE.match(stripped)
        if header_match:
            if any(l.strip() for l in current_lines):
                sections.append((current_title, current_lines))
            current_title = header_match.group(2).strip()
            current_lines = [line]
            continue

        current_lines.append(line)

    if any(l.strip() for l in current_lines):
        sections.append((current_title, current_lines))

    # Drop heading-only shells without body lines if immediately followed by another section
    result: list[tuple[str, str]] = []
    for title, sec_lines in sections:
        section_text = "".join(sec_lines).strip("\r\n")
        if not section_text.strip():
            continue
        # Check if section has only a single header line and no body
        non_empty = [l for l in sec_lines if l.strip()]
        if (
            title != "Introduction"
            and len(non_empty) == 1
            and _HEADER_RE.match(non_empty[0].rstrip("\r\n"))
        ):
            continue
        result.append((title, section_text))

    return result


def structure_aware_chunk(
    text: str,
    source_path: str,
    max_chunk_size: int = 500,
    overlap: int = 50,
) -> list[DocumentChunk]:
    """
    Split Markdown cleanly by fence-aware headings first, then apply
    token-bounded splitting while preserving formatting and indentation.
    """
    sections = _split_markdown_sections(text)
    if not sections:
        chunks = fixed_size_chunk(text, source_path, max_chunk_size, overlap)
        for chunk in chunks:
            chunk.strategy = "structure_aware"
        return chunks

    chunks: list[DocumentChunk] = []
    chunk_idx = 0
    for title, section_text in sections:
        sub_chunks = fixed_size_chunk(
            section_text,
            source_path=source_path,
            chunk_size=max_chunk_size,
            overlap=overlap,
            start_index=chunk_idx,
            section_title=title,
        )
        for sc in sub_chunks:
            sc.strategy = "structure_aware"
        chunks.extend(sub_chunks)
        chunk_idx += len(sub_chunks)

    return chunks


@dataclass
class _SemanticUnit:
    text: str
    is_code: bool = False


def _split_prose_sentences(paragraph: str) -> list[str]:
    """Split a prose block into contiguous sentence slices preserving exact whitespace."""
    parts = _SENTENCE_SPLIT_RE.split(paragraph)
    if len(parts) == 1:
        return [paragraph]

    units: list[str] = []
    i = 0
    while i < len(parts):
        if i + 1 < len(parts):
            units.append(parts[i] + parts[i + 1])
            i += 2
        else:
            if parts[i]:
                units.append(parts[i])
            i += 1
    return units


def _extract_semantic_units(section_text: str) -> list[_SemanticUnit]:
    """
    Break a section into contiguous units while keeping fenced code blocks
    intact and preserving exact newlines and indentation across units.
    """
    lines = section_text.splitlines(keepends=True)
    raw_blocks: list[_SemanticUnit] = []
    in_fence = False
    fence_char = ""
    fence_len = 0
    buf: list[str] = []

    def flush_prose_buf() -> None:
        if not buf:
            return
        prose_text = "".join(buf)
        buf.clear()
        # Split prose on blank lines while attaching trailing blank-line newlines to each block
        pos = 0
        for match in re.finditer(r"(\r?\n[ \t]*\r?\n+)", prose_text):
            end = match.end()
            raw_blocks.append(_SemanticUnit(text=prose_text[pos:end], is_code=False))
            pos = end
        if pos < len(prose_text):
            raw_blocks.append(_SemanticUnit(text=prose_text[pos:], is_code=False))

    for line in lines:
        stripped = line.rstrip("\r\n")
        if in_fence:
            buf.append(line)
            if _is_closing_fence(line, fence_char, fence_len):
                in_fence = False
                raw_blocks.append(_SemanticUnit(text="".join(buf), is_code=True))
                buf.clear()
            continue

        fence_match = _FENCE_OPEN_RE.match(stripped)
        if fence_match:
            flush_prose_buf()
            in_fence = True
            marker = fence_match.group(1)
            fence_char = marker[0]
            fence_len = len(marker)
            buf.append(line)
            continue

        buf.append(line)

    if in_fence and buf:
        raw_blocks.append(_SemanticUnit(text="".join(buf), is_code=True))
        buf.clear()
    else:
        flush_prose_buf()

    # Further split multi-sentence prose paragraphs so topic shifts within sections are caught
    units: list[_SemanticUnit] = []
    for block in raw_blocks:
        if block.is_code:
            units.append(block)
            continue
        # Keep leading heading line attached to the following unit so headers never orphan
        if (
            _HEADER_RE.match(block.text.strip("\r\n"))
            and block.text.count("\n") <= 2
            and count_tokens(block.text) <= 40
        ):
            units.append(block)
            continue
        for sent in _split_prose_sentences(block.text):
            if sent:
                units.append(_SemanticUnit(text=sent, is_code=False))

    # Merge tiny standalone heading units forward into their immediately following unit
    merged: list[_SemanticUnit] = []
    idx = 0
    while idx < len(units):
        u = units[idx]
        first_line = u.text.strip("\r\n").splitlines()[0] if u.text.strip() else ""
        if (
            not u.is_code
            and "\n" in u.text
            and len(u.text.strip("\r\n").splitlines()) == 1
            and _HEADER_RE.match(first_line)
            and idx + 1 < len(units)
        ):
            nxt = units[idx + 1]
            merged.append(_SemanticUnit(text=u.text + nxt.text, is_code=nxt.is_code))
            idx += 2
        else:
            merged.append(u)
            idx += 1

    return merged


def semantic_chunk(
    text: str,
    source_path: str,
    max_chunk_size: int | None = None,
    overlap: int | None = None,
    similarity_threshold: float | None = None,
    min_chunk_size: int = 40,
    embed_fn: Callable[[Sequence[str]], Sequence[Sequence[float]]] | None = None,
) -> list[DocumentChunk]:
    """
    Split Markdown using fence-aware structure and embedding cosine-similarity
    breakpoints bounded cleanly by max_chunk_size tokens (default 500).
    """
    max_tokens = max_chunk_size or settings.chunk_size_tokens
    overlap_tokens = overlap if overlap is not None else settings.chunk_overlap_tokens
    threshold = (
        similarity_threshold
        if similarity_threshold is not None
        else settings.semantic_similarity_threshold
    )

    sections = _split_markdown_sections(text)
    if not sections:
        sections = [("Introduction", text.strip("\r\n"))] if text.strip() else []

    if not sections:
        return []

    chunks: list[DocumentChunk] = []
    chunk_idx = 0
    embedder = embed_fn or _default_embed_texts

    for title, section_text in sections:
        units = _extract_semantic_units(section_text)
        if not units:
            continue

        if len(units) == 1 or count_tokens(section_text) <= min_chunk_size:
            single_text = "".join(u.text for u in units)
            for piece in _split_oversized_text(
                single_text, chunk_size=max_tokens, overlap=overlap_tokens
            ):
                chunks.append(
                    DocumentChunk(
                        content=piece,
                        source_path=source_path,
                        chunk_index=chunk_idx,
                        strategy="semantic",
                        section_title=title,
                        token_count=count_tokens(piece),
                    )
                )
                chunk_idx += 1
            continue

        unit_texts = [u.text.strip() for u in units]
        embeddings = embedder(unit_texts)
        adjacent_sims = [
            _cosine_similarity(embeddings[i], embeddings[i + 1])
            for i in range(len(units) - 1)
        ]

        current_parts: list[str] = []
        current_tokens = 0

        def flush_current(
            carry_overlap_for_next_tokens: int = 0,
            sec_title: str = title,
        ) -> None:
            nonlocal chunk_idx, current_parts, current_tokens
            joined = "".join(current_parts).strip("\r\n")
            prev_parts = list(current_parts)
            current_parts = []
            current_tokens = 0
            if joined.strip():
                for piece in _split_oversized_text(
                    joined, chunk_size=max_tokens, overlap=overlap_tokens
                ):
                    chunks.append(
                        DocumentChunk(
                            content=piece,
                            source_path=source_path,
                            chunk_index=chunk_idx,
                            strategy="semantic",
                            section_title=sec_title,
                            token_count=count_tokens(piece),
                        )
                    )
                    chunk_idx += 1

            if carry_overlap_for_next_tokens > 0 and overlap_tokens > 0:
                overlap_parts: list[str] = []
                ov_tok = 0
                for prev in reversed(prev_parts):
                    ptok = count_tokens(prev)
                    if ov_tok + ptok > overlap_tokens:
                        break
                    if ov_tok + ptok + carry_overlap_for_next_tokens > max_tokens:
                        break
                    overlap_parts.insert(0, prev)
                    ov_tok += ptok
                current_parts = overlap_parts
                current_tokens = ov_tok

        for idx, unit in enumerate(units):
            unit_tokens = count_tokens(unit.text)

            if current_parts and current_tokens + unit_tokens > max_tokens:
                flush_current(carry_overlap_for_next_tokens=unit_tokens)
                current_parts.append(unit.text)
                current_tokens += unit_tokens
            else:
                current_parts.append(unit.text)
                current_tokens += unit_tokens

            if idx < len(units) - 1:
                next_unit = units[idx + 1]
                next_tokens = count_tokens(next_unit.text)
                is_topic_shift = adjacent_sims[idx] < threshold
                # Keep an intro sentence attached to an immediately following code block
                # when they fit comfortably together within the 500-token budget.
                keep_code_with_intro = (
                    next_unit.is_code and current_tokens + next_tokens <= max_tokens
                )
                if (
                    is_topic_shift
                    and current_tokens >= min_chunk_size
                    and not keep_code_with_intro
                ):
                    flush_current()

        flush_current()

    return chunks
