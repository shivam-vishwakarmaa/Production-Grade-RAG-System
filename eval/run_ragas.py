import json
import asyncio
import pandas as pd
from datasets import Dataset
from ragas import evaluate
from ragas.metrics import faithfulness, answer_relevancy, context_precision, context_recall
from app.generation.generator import generate_answer

async def run_ragas():
    with open("eval/golden_qa_set.json", "r") as f:
        golden_qa = json.load(f)
        
    data = {
        "question": [],
        "answer": [],
        "contexts": [],
        "ground_truth": []
    }
    
    for qa in golden_qa:
        result = await generate_answer(qa["question"])
        data["question"].append(qa["question"])
        data["answer"].append(result["answer"])
        data["contexts"].append(result["context_used"])
        data["ground_truth"].append(qa["expected_answer"])
        
    dataset = Dataset.from_dict(data)
    
    # Run evaluation
    result = evaluate(
        dataset,
        metrics=[
            faithfulness,
            answer_relevancy,
            context_precision,
            context_recall,
        ],
    )
    
    df = result.to_pandas()
    df.to_csv("eval/results/ragas_evaluation.csv", index=False)
    print(result)

if __name__ == "__main__":
    asyncio.run(run_ragas())
