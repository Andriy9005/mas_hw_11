from __future__ import annotations

import json
import uuid
from pathlib import Path

import pytest
from deepeval.test_case import LLMTestCase

from config import GRAPH_RECURSION_LIMIT
from supervisor import build_supervisor
from tests.eval_config import answer_relevancy, correctness, research_report_quality
from tests.helpers import load_golden_dataset, proposed_report, require_live_evals


def test_golden_dataset_shape_and_balance():
    data = load_golden_dataset()
    assert 15 <= len(data) <= 20
    assert all(set(item) == {"input", "expected_output", "category"} for item in data)
    counts = {category: sum(item["category"] == category for item in data) for category in {
        "happy_path", "edge_case", "failure_case"
    }}
    assert all(3 <= count <= 7 for count in counts.values())
    assert all(item["input"].strip() and item["expected_output"].strip() for item in data)


@pytest.mark.live_eval
def test_full_golden_dataset():
    """Run all 15 cases and persist a score baseline, including below-threshold cases."""
    require_live_evals()
    dataset = load_golden_dataset()
    rows = []

    for item in dataset:
        supervisor = build_supervisor()
        config = {
            "configurable": {"thread_id": str(uuid.uuid4())},
            "recursion_limit": GRAPH_RECURSION_LIMIT,
        }
        result = supervisor.invoke(
            {"messages": [{"role": "user", "content": item["input"]}]}, config=config
        )
        actual = proposed_report(result)
        assert actual.strip(), f"Pipeline returned no report for: {item['input']}"

        case = LLMTestCase(
            input=item["input"],
            actual_output=actual,
            expected_output=item["expected_output"],
        )
        metric_rows = {}
        for metric in (answer_relevancy, correctness, research_report_quality):
            metric.measure(case)
            metric_rows[metric.name] = {
                "score": metric.score,
                "threshold": metric.threshold,
                "passed": bool(metric.score is not None and metric.score >= metric.threshold),
                "reason": metric.reason,
            }
        rows.append({
            "input": item["input"],
            "category": item["category"],
            "metrics": metric_rows,
        })

    results_dir = Path(__file__).parent / "results"
    results_dir.mkdir(exist_ok=True)
    (results_dir / "e2e_baseline.json").write_text(
        json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    # Baseline gate: every case is evaluated and the average of each metric must
    # meet its deliberately moderate initial threshold. Individual low scores remain visible.
    for metric in (answer_relevancy, correctness, research_report_quality):
        average = sum(row["metrics"][metric.name]["score"] for row in rows) / len(rows)
        assert average >= metric.threshold, f"{metric.name} average {average:.3f} < {metric.threshold}"
