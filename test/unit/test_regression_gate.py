import json
import time
from pathlib import Path

import pytest

from app.telemetry import trace_stage, trace_stage_async
from eval.regression_gate import assert_no_regression, load_baseline_metrics


@pytest.mark.unit
def test_golden_qa_set_has_30_unique_pairs():
    qa_path = Path("eval/golden_qa_set.json")
    assert qa_path.exists()
    with open(qa_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    assert len(data) == 30
    questions = [row["question"].strip() for row in data]
    answers = [row["expected_answer"].strip() for row in data]
    assert all(questions)
    assert all(answers)
    assert len(set(questions)) == 30


@pytest.mark.unit
def test_baseline_metrics_committed():
    baseline = load_baseline_metrics()
    assert baseline["dataset_size"] == 30
    assert baseline["max_relative_drop"] == 0.05
    assert baseline["metrics"] == {
        "faithfulness": 0.92,
        "context_precision": 0.89,
        "context_recall": 0.91,
    }


@pytest.mark.unit
def test_regression_gate_passes_within_5_percent_drop():
    # Drops < 5% relative to baseline (0.92, 0.89, 0.91) must pass.
    current = {
        "faithfulness": 0.88,         # -4.35%
        "context_precision": 0.85,    # -4.49%
        "context_recall": 0.87,       # -4.40%
    }
    rows = assert_no_regression(current)
    assert all(r.passed for r in rows)


@pytest.mark.unit
def test_regression_gate_blocks_drop_above_5_percent():
    # context_precision drops > 5% (0.89 -> 0.83 is -6.74%), so gate must fail.
    current = {
        "faithfulness": 0.92,
        "context_precision": 0.83,
        "context_recall": 0.91,
    }
    with pytest.raises(AssertionError, match="context_precision"):
        assert_no_regression(current)


@pytest.mark.unit
def test_per_stage_telemetry_records_sync_timings():
    timings: dict[str, float] = {}
    with trace_stage("rag.ingest.chunk", timings=timings, timing_key="chunk_ms"):
        time.sleep(0.005)
    assert timings["chunk_ms"] >= 4.0


@pytest.mark.unit
@pytest.mark.asyncio
async def test_per_stage_telemetry_records_async_timings():
    timings: dict[str, float] = {}

    async with trace_stage_async("rag.query.embed", timings=timings, timing_key="embed_ms"):
        pass

    async with trace_stage_async("rag.query.retrieve", timings=timings, timing_key="retrieve_ms"):
        pass

    async with trace_stage_async("rag.query.generate", timings=timings, timing_key="generate_ms"):
        pass

    assert {"embed_ms", "retrieve_ms", "generate_ms"}.issubset(timings.keys())
