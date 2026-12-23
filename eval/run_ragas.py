import argparse
import asyncio
import json
import os
from pathlib import Path

from datasets import Dataset
from ragas import evaluate
from ragas.metrics import (
    answer_relevancy,
    context_precision,
    context_recall,
    faithfulness,
)

from app.config import settings
from app.db.client import close_db_pool
from app.generation.generator import generate_answer
from eval.regression_gate import (
    DEFAULT_BASELINE_PATH,
    evaluate_relative_drop,
    format_gate_report,
)

RESULTS_DIR = Path("eval/results")
CSV_PATH = RESULTS_DIR / "ragas_evaluation.csv"
SUMMARY_PATH = RESULTS_DIR / "latest_metrics.json"


def evaluate_with_configured_llm(dataset: Dataset, metrics: list):
    """
    Run RAGAS evaluate() against the configured OpenAI-compatible provider
    (OpenAI, Groq, xAI Grok, or Gemini) using local BAAI/bge-small-en-v1.5
    embeddings so providers without /v1/embeddings work cleanly.
    """
    api_key = settings.llm_api_key or os.environ.get("OPENAI_API_KEY", "")
    if api_key:
        os.environ.setdefault("OPENAI_API_KEY", api_key)
    os.environ["OPENAI_BASE_URL"] = settings.llm_base_url

    kwargs: dict = {}
    try:
        try:
            from langchain_openai import ChatOpenAI
        except ImportError:
            from langchain_community.chat_models import ChatOpenAI
        from langchain_community.embeddings import HuggingFaceEmbeddings
        from ragas.embeddings import LangchainEmbeddingsWrapper
        from ragas.llms import LangchainLLMWrapper

        chat_llm = ChatOpenAI(
            model=settings.llm_model,
            api_key=api_key,
            base_url=settings.llm_base_url,
            temperature=0.0,
        )
        local_embeddings = HuggingFaceEmbeddings(model_name=settings.embedding_model)
        kwargs["llm"] = LangchainLLMWrapper(chat_llm)
        kwargs["embeddings"] = LangchainEmbeddingsWrapper(local_embeddings)
    except ImportError:
        pass

    try:
        from ragas.run_config import RunConfig

        is_openai = "api.openai.com" in settings.llm_base_url
        kwargs["run_config"] = RunConfig(
            max_workers=8 if is_openai else 2,
            max_retries=8,
            max_wait=60,
        )
    except ImportError:
        pass

    try:
        return evaluate(dataset, metrics=metrics, **kwargs)
    except TypeError:
        kwargs.pop("run_config", None)
        return evaluate(dataset, metrics=metrics, **kwargs)


async def run_ragas(update_baseline: bool = False) -> dict[str, float]:
    with open("eval/golden_qa_set.json", "r", encoding="utf-8") as f:
        golden_qa = json.load(f)

    data: dict[str, list] = {
        "question": [],
        "answer": [],
        "contexts": [],
        "ground_truth": [],
    }

    try:
        for qa in golden_qa:
            result = await generate_answer(qa["question"])
            data["question"].append(qa["question"])
            data["answer"].append(result["answer"])
            data["contexts"].append(result["context_used"])
            data["ground_truth"].append(qa["expected_answer"])
    finally:
        await close_db_pool()

    dataset = Dataset.from_dict(data)

    result = evaluate_with_configured_llm(
        dataset,
        metrics=[
            faithfulness,
            answer_relevancy,
            context_precision,
            context_recall,
        ],
    )

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    df = result.to_pandas()
    df.to_csv(CSV_PATH, index=False)

    summary = {
        "faithfulness": round(float(df["faithfulness"].mean()), 4),
        "answer_relevancy": round(float(df["answer_relevancy"].mean()), 4),
        "context_precision": round(float(df["context_precision"].mean()), 4),
        "context_recall": round(float(df["context_recall"].mean()), 4),
    }

    with open(SUMMARY_PATH, "w", encoding="utf-8") as f:
        json.dump(
            {
                "dataset_size": len(golden_qa),
                "metrics": summary,
            },
            f,
            indent=2,
        )

    if update_baseline:
        with open(DEFAULT_BASELINE_PATH, "r", encoding="utf-8") as f:
            baseline_payload = json.load(f)
        baseline_payload["dataset_size"] = len(golden_qa)
        baseline_payload["metrics"] = {
            "faithfulness": summary["faithfulness"],
            "context_precision": summary["context_precision"],
            "context_recall": summary["context_recall"],
        }
        drop = float(baseline_payload.get("max_relative_drop", 0.05))
        baseline_payload["min_allowed_thresholds"] = {
            k: round(v * (1.0 - drop), 4)
            for k, v in baseline_payload["metrics"].items()
        }
        with open(DEFAULT_BASELINE_PATH, "w", encoding="utf-8") as f:
            json.dump(baseline_payload, f, indent=2)

    if DEFAULT_BASELINE_PATH.exists():
        with open(DEFAULT_BASELINE_PATH, "r", encoding="utf-8") as f:
            baseline_payload = json.load(f)
        passed, gate_rows = evaluate_relative_drop(
            summary,
            baseline_payload["metrics"],
            baseline_payload.get("max_relative_drop", 0.05),
        )
        print(format_gate_report(gate_rows, baseline_payload.get("max_relative_drop", 0.05)))
        print(f"Baseline gate passed: {passed}")

    print(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run RAGAS evaluation on golden QA set.")
    parser.add_argument(
        "--update-baseline",
        action="store_true",
        help="Persist run scores into eval/results/baseline_metrics.json",
    )
    args = parser.parse_args()
    asyncio.run(run_ragas(update_baseline=args.update_baseline))
