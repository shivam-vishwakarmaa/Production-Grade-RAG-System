import math
import threading

import numpy as np
import pytest

from app.embeddings import aembed_text, encode_texts_with_model


class _FakeTokenizer:
    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        # Map tokens: 'a' -> 1, 'b' -> 2
        return [1 if tok == "a" else 2 for tok in text.split()]

    def decode(self, token_ids: list[int], skip_special_tokens: bool = True) -> str:
        return " ".join("a" if tid == 1 else "b" for tid in token_ids)


class _FakeWindowedModel:
    def __init__(self, max_seq_length: int):
        self.max_seq_length = max_seq_length
        self.tokenizer = _FakeTokenizer()
        self.calls: list[list[str]] = []

    def encode(self, texts: list[str], normalize_embeddings: bool = True):
        self.calls.append(list(texts))
        out = []
        for t in texts:
            toks = t.split()
            a_ratio = toks.count("a") / max(1, len(toks))
            b_ratio = toks.count("b") / max(1, len(toks))
            vec = np.array([a_ratio, b_ratio], dtype=np.float32)
            norm = float(np.linalg.norm(vec))
            out.append(vec / norm if norm > 0 else vec)
        return np.array(out, dtype=np.float32)


@pytest.mark.unit
def test_windowed_encoding_prevents_256_token_truncation():
    # First 260 tokens are 'a', remaining 240 tokens are 'b' (500 tokens total).
    # A naive 256-token model would produce [1.0, 0.0], ignoring 'b' completely.
    long_text = " ".join(["a"] * 260 + ["b"] * 240)
    model = _FakeWindowedModel(max_seq_length=256)

    vecs = encode_texts_with_model([long_text], model, overlap_tokens=32)

    assert len(vecs) == 1
    vec = vecs[0]
    norm = math.sqrt(sum(x * x for x in vec))
    assert math.isclose(norm, 1.0, rel_tol=1e-5)
    # Both halves of the 500-token chunk are represented in the pooled embedding.
    assert vec[0] > 0.4 and vec[1] > 0.4


@pytest.mark.unit
def test_512_token_model_encodes_500_token_chunk_in_single_pass():
    chunk_text = " ".join(["a"] * 500)
    model = _FakeWindowedModel(max_seq_length=512)

    vecs = encode_texts_with_model([chunk_text], model)

    assert len(vecs) == 1
    assert len(model.calls) == 1
    assert model.calls[0] == [chunk_text]


@pytest.mark.unit
@pytest.mark.asyncio
async def test_aembed_text_offloads_off_event_loop():
    caller_thread = threading.get_ident()
    worker_threads: list[int] = []

    def fake_embed(texts):
        worker_threads.append(threading.get_ident())
        return [[0.5, 0.5] for _ in texts]

    vec = await aembed_text("hello", embed_fn=fake_embed)
    assert vec == [0.5, 0.5]
    assert len(worker_threads) == 1
    assert worker_threads[0] != caller_thread
