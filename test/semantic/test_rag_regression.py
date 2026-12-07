import json
import os
from pathlib import Path

import pytest
from datasets import Dataset
from ragas import evaluate
from ragas.metrics import context_precision, context_recall, faithfulness

from app.config import settings
from app.db.client import close_db_pool
from app.generation.generator import generate_answer
from eval.regression_gate import assert_no_regression, format_gate_report

GOLDEN_QA_PATH = Path("eval/golden_qa_set.json")
RESULTS_DIR = Path("eval/results")


def load_golden_qa_set() -> list[dict]:
    with open(GOLDEN_QA_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


@pytest.mark.semantic
@pytest.mark.asyncio
async def test_rag_regression_gate():
    """
    Tier 3 semantic quality & retrieval regression gate.
    Runs the 30-pair golden benchmark against seeded pgvector + LLM and
    blocks PRs if faithfulness, context_precision, or context_recall drops > 5%
    relative to eval/results/baseline_metrics.json.
    """
    if settings.llm_api_key:
        os.environ.setdefault("OPENAI_API_KEY", settings.llm_api_key)

    golden_qa = load_golden_qa_set()
    assert len(golden_qa) == 30

    data: dict[str, list] = {
        "question": [],
        "answer": [],
        "contexts": [],
        "ground_truth": [],
    }

    try:
        for qa in golden_qa:
            result = await generate_answer(qa["question"])
            assert result["context_used"], (
                f"No context retrieved for question '{qa['question']}'. "
                "Ensure corpus ingestion ran before the semantic regression suite."
            )
            data["question"].append(qa["question"])
            data["answer"].append(result["answer"])
            data["contexts"].append(result["context_used"])
            data["ground_truth"].append(qa["expected_answer"])
    finally:
        await close_db_pool()

    dataset = Dataset.from_dict(data)
    eval_result = evaluate(
        dataset,
        metrics=[faithfulness, context_precision, context_recall],
    )
    df = eval_result.to_pandas()

    current_metrics = {
        "faithfulness": round(float(df["faithfulness"].mean()), 4),
        "context_precision": round(float(df["context_precision"].mean()), 4),
        "context_recall": round(float(df["context_recall"].mean()), 4),
    }

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    with open(RESULTS_DIR / "latest_metrics.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "dataset_size": len(golden_qa),
                "metrics": current_metrics,
            },
            f,
            indent=2,
        )

    gate_rows = assert_no_regression(current_metrics)
    print("\n" + format_gate_report(gate_rows, 0.05))
