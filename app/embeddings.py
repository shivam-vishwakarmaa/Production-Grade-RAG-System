import asyncio
import threading
from collections.abc import Callable, Sequence
from typing import Any

import numpy as np

from app.config import settings

_model: Any = None
_model_lock = threading.Lock()


def get_embedding_model() -> Any:
    """Lazily load and cache a single SentenceTransformer instance per process."""
    global _model
    if _model is None:
        with _model_lock:
            if _model is None:
                from sentence_transformers import SentenceTransformer

                _model = SentenceTransformer(settings.embedding_model)
    return _model


def l2_normalize(vector: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(vector))
    if norm == 0.0:
        return vector
    return vector / norm


def _pool_window_embeddings(
    window_vectors: Sequence[Sequence[float]],
    window_weights: Sequence[int],
) -> list[float]:
    """Weighted-mean pool window embeddings and L2-normalize to unit cosine norm."""
    arr = np.asarray(window_vectors, dtype=np.float32)
    weights = np.asarray(window_weights, dtype=np.float32)
    if arr.ndim == 1:
        return l2_normalize(arr).tolist()
    total_w = float(weights.sum())
    if total_w <= 0.0:
        pooled = arr.mean(axis=0)
    else:
        pooled = (arr * weights[:, None]).sum(axis=0) / total_w
    return l2_normalize(pooled).tolist()


def encode_texts_with_model(
    texts: Sequence[str],
    model: Any,
    overlap_tokens: int = 32,
) -> list[list[float]]:
    """
    Encode texts without silently truncating inputs longer than model.max_seq_length.

    Inputs exceeding the model's token budget are split into overlapping token
    windows, encoded in batch, weighted-mean pooled, and L2-normalized.
    """
    if not texts:
        return []

    tokenizer = getattr(model, "tokenizer", None)
    max_seq_len = int(getattr(model, "max_seq_length", 512) or 512)
    effective_max = max(32, max_seq_len - 2)

    if tokenizer is None:
        encoded = model.encode(list(texts), normalize_embeddings=True)
        return [np.asarray(v, dtype=np.float32).tolist() for v in encoded]

    short_indices: list[int] = []
    short_texts: list[str] = []
    long_slices: list[tuple[int, list[str], list[int]]] = []

    for idx, text in enumerate(texts):
        token_ids = tokenizer.encode(text, add_special_tokens=False)
        if len(token_ids) <= effective_max:
            short_indices.append(idx)
            short_texts.append(text)
            continue

        stride = max(1, effective_max - min(overlap_tokens, effective_max // 2))
        window_texts: list[str] = []
        window_weights: list[int] = []
        for start in range(0, len(token_ids), stride):
            window_ids = token_ids[start : start + effective_max]
            if not window_ids:
                break
            window_texts.append(
                tokenizer.decode(window_ids, skip_special_tokens=True)
            )
            window_weights.append(len(window_ids))
            if start + effective_max >= len(token_ids):
                break
        long_slices.append((idx, window_texts, window_weights))

    results: list[list[float] | None] = [None] * len(texts)

    if short_texts:
        short_vecs = model.encode(short_texts, normalize_embeddings=True)
        for idx, vec in zip(short_indices, short_vecs):
            results[idx] = np.asarray(vec, dtype=np.float32).tolist()

    for idx, window_texts, window_weights in long_slices:
        win_vecs = model.encode(window_texts, normalize_embeddings=True)
        results[idx] = _pool_window_embeddings(win_vecs, window_weights)

    return [vec if vec is not None else [] for vec in results]


def embed_texts(texts: Sequence[str]) -> list[list[float]]:
    """Synchronous batch embedding using the shared model and window pooling."""
    model = get_embedding_model()
    return encode_texts_with_model(texts, model)


def embed_text(text: str) -> list[float]:
    """Synchronous single-text embedding."""
    return embed_texts([text])[0]


async def aembed_texts(
    texts: Sequence[str],
    embed_fn: Callable[[Sequence[str]], list[list[float]]] | None = None,
) -> list[list[float]]:
    """Non-blocking async batch embedding offloaded to a worker thread."""
    fn = embed_fn or embed_texts
    return await asyncio.to_thread(fn, list(texts))


async def aembed_text(
    text: str,
    embed_fn: Callable[[Sequence[str]], list[list[float]]] | None = None,
) -> list[float]:
    """Non-blocking async single-text embedding offloaded to a worker thread."""
    vectors = await aembed_texts([text], embed_fn=embed_fn)
    return vectors[0]
