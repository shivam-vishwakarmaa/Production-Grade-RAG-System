import json
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

DEFAULT_BASELINE_PATH = Path("eval/results/baseline_metrics.json")
DEFAULT_MAX_RELATIVE_DROP = 0.05


@dataclass
class MetricGateResult:
    metric: str
    baseline: float
    current: float
    relative_drop: float
    min_allowed: float
    passed: bool


def load_baseline_metrics(baseline_path: Path = DEFAULT_BASELINE_PATH) -> dict:
    with open(baseline_path, "r", encoding="utf-8") as f:
        return json.load(f)


def evaluate_relative_drop(
    current_metrics: Mapping[str, float],
    baseline_metrics: Mapping[str, float],
    max_relative_drop: float = DEFAULT_MAX_RELATIVE_DROP,
) -> tuple[bool, list[MetricGateResult]]:
    """
    Compare current retrieval/faithfulness metrics against baseline values.

    A metric fails when relative degradation `(baseline - current) / baseline`
    strictly exceeds `max_relative_drop` (default 5%).
    """
    results: list[MetricGateResult] = []
    all_passed = True

    for metric_name, base_val in baseline_metrics.items():
        if metric_name not in current_metrics:
            raise KeyError(f"Missing required metric in evaluation run: '{metric_name}'")

        baseline = float(base_val)
        current = float(current_metrics[metric_name])
        if baseline > 0.0:
            relative_drop = (baseline - current) / baseline
            min_allowed = baseline * (1.0 - max_relative_drop)
        else:
            relative_drop = 0.0
            min_allowed = 0.0

        passed = relative_drop <= (max_relative_drop + 1e-12)
        if not passed:
            all_passed = False

        results.append(
            MetricGateResult(
                metric=metric_name,
                baseline=baseline,
                current=current,
                relative_drop=relative_drop,
                min_allowed=min_allowed,
                passed=passed,
            )
        )

    return all_passed, results


def format_gate_report(results: list[MetricGateResult], max_relative_drop: float) -> str:
    lines = [
        f"RAG Regression Gate (max allowed relative drop: {max_relative_drop * 100:.1f}%):",
        "metric              baseline   current    min_allowed   rel_drop    status",
    ]
    for r in results:
        status = "PASS" if r.passed else "FAIL"
        lines.append(
            f"{r.metric:<19} {r.baseline:>8.4f}  {r.current:>8.4f}   "
            f"{r.min_allowed:>10.4f}   {r.relative_drop * 100:>6.2f}%    {status}"
        )
    return "\n".join(lines)


def assert_no_regression(
    current_metrics: Mapping[str, float],
    baseline_path: Path = DEFAULT_BASELINE_PATH,
    max_relative_drop: float | None = None,
) -> list[MetricGateResult]:
    baseline_payload = load_baseline_metrics(baseline_path)
    threshold = (
        float(max_relative_drop)
        if max_relative_drop is not None
        else float(baseline_payload.get("max_relative_drop", DEFAULT_MAX_RELATIVE_DROP))
    )
    baseline_metrics = baseline_payload["metrics"]
    passed, results = evaluate_relative_drop(
        current_metrics=current_metrics,
        baseline_metrics=baseline_metrics,
        max_relative_drop=threshold,
    )
    report = format_gate_report(results, threshold)
    if not passed:
        raise AssertionError(f"Retrieval/generation regression detected:\n{report}")
    return results
