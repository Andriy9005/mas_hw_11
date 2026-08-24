from __future__ import annotations

import pytest
from deepeval import assert_test
from deepeval.test_case import LLMTestCase

from agents.critic import build_critic
from tests.eval_config import critique_quality
from tests.fake_tools import ALL_EVIDENCE_TOOLS
from tests.helpers import require_live_evals


@pytest.mark.live_eval
@pytest.mark.parametrize(
    "findings, expected_verdict",
    [
        (
            "Naive RAG retrieves fixed chunks. Sentence-window retrieval returns neighboring "
            "context. Source: https://example.org/rag-evaluation. The trade-offs and use cases "
            "are explicitly compared.",
            "APPROVE",
        ),
        ("Naive RAG uses chunks. No evidence or comparison is provided.", "REVISE"),
    ],
)
def test_critique_quality(findings, expected_verdict):
    require_live_evals()
    prompt = (
        "ORIGINAL USER REQUEST: Compare naive RAG and sentence-window retrieval and cite evidence.\n\n"
        f"RESEARCH FINDINGS:\n{findings}"
    )
    result = build_critic(ALL_EVIDENCE_TOOLS).invoke(
        {"messages": [{"role": "user", "content": prompt}]}
    )
    critique = result["structured_response"]
    assert critique.verdict == expected_verdict
    if critique.verdict == "APPROVE":
        assert not critique.critical_issues
    else:
        assert critique.critical_issues and critique.revision_instructions
    assert_test(
        LLMTestCase(input=prompt, actual_output=critique.model_dump_json(indent=2)),
        [critique_quality],
    )


def test_critique_contract():
    approve = {"verdict": "APPROVE", "critical_issues": [], "revision_instructions": []}
    revise = {
        "verdict": "REVISE",
        "critical_issues": ["The requested comparison is missing."],
        "revision_instructions": ["Add a supported comparison of both methods."],
    }
    assert not approve["critical_issues"]
    assert revise["critical_issues"] and revise["revision_instructions"]
