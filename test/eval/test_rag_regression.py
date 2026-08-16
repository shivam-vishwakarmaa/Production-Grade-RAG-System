import json
import pytest
from deepeval import assert_test
from deepeval.metrics import FaithfulnessMetric, AnswerRelevancyMetric
from deepeval.test_case import LLMTestCase
from app.generation.generator import generate_answer

FAITHFULNESS_THRESHOLD = 0.85
ANSWER_RELEVANCY_THRESHOLD = 0.80

def load_golden_qa_set():
    with open("eval/golden_qa_set.json", "r") as f:
        return json.load(f)

@pytest.mark.asyncio
@pytest.mark.parametrize("qa", load_golden_qa_set())
async def test_rag_quality(qa):
    # This requires the real DB and real API keys.
    result = await generate_answer(qa["question"])
    
    test_case = LLMTestCase(
        input=qa["question"],
        actual_output=result["answer"],
        retrieval_context=result["context_used"],
    )
    
    # We use gpt-4o-mini as the judge as specified.
    # We can pass the model explicitly to metrics if needed. DeepEval uses the OpenAI env var by default.
    assert_test(test_case, [
        FaithfulnessMetric(threshold=FAITHFULNESS_THRESHOLD, model="gpt-4o-mini"),
        AnswerRelevancyMetric(threshold=ANSWER_RELEVANCY_THRESHOLD, model="gpt-4o-mini"),
    ])
