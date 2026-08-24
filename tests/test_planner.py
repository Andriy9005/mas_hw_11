from __future__ import annotations

import json

import pytest
from deepeval import assert_test
from deepeval.test_case import LLMTestCase

from agents.planner import build_planner
from tests.eval_config import plan_quality
from tests.fake_tools import knowledge_search, search_web
from tests.helpers import require_live_evals


@pytest.mark.live_eval
def test_plan_quality():
    require_live_evals()
    request = "Compare naive RAG with sentence-window retrieval and recommend when to use each."
    result = build_planner([knowledge_search, search_web]).invoke(
        {"messages": [{"role": "user", "content": request}]}
    )
    plan = result["structured_response"]

    # Deterministic schema assertions make malformed plans fail clearly before judging.
    assert plan.tasks
    assert all(task.question.strip() and task.preferred_sources for task in plan.tasks)
    assert plan.success_criteria

    case = LLMTestCase(input=request, actual_output=plan.model_dump_json(indent=2))
    assert_test(case, [plan_quality])


def test_plan_schema_fixture_is_structured():
    fixture = {
        "objective": "Compare two retrieval designs",
        "domain_summary": "Both designs trade retrieval precision for returned context.",
        "tasks": [
            {
                "id": 1,
                "question": "How does each method select and expand context?",
                "preferred_sources": ["knowledge_base", "web"],
                "rationale": "Defines the central comparison.",
            }
        ],
        "success_criteria": ["Compare precision, context coherence, latency, and use cases."],
    }
    assert json.loads(json.dumps(fixture))["tasks"][0]["preferred_sources"]
