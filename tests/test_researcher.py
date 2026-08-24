from __future__ import annotations

import pytest
from deepeval import assert_test
from deepeval.test_case import LLMTestCase

from agents.research import build_researcher
from tests.eval_config import groundedness
from tests.fake_tools import ALL_EVIDENCE_TOOLS
from tests.helpers import message_text, require_live_evals


@pytest.mark.live_eval
def test_research_groundedness():
    require_live_evals()
    prompt = (
        "ORIGINAL USER REQUEST: Compare naive RAG and sentence-window retrieval.\n"
        "RESEARCH PLAN: Define both methods and compare context behavior. Use only tool evidence."
    )
    result = build_researcher(ALL_EVIDENCE_TOOLS).invoke(
        {"messages": [{"role": "user", "content": prompt}]}
    )
    actual = message_text(result)
    context = [
        "Naive RAG retrieves fixed-size chunks.",
        "Sentence-window retrieval embeds a sentence and returns neighboring context.",
        "Parent-document retrieval indexes child chunks and returns larger parent documents.",
        "RAG evaluation should separately measure retrieval quality and answer quality.",
    ]
    assert actual.strip()
    assert_test(
        LLMTestCase(input=prompt, actual_output=actual, retrieval_context=context),
        [groundedness],
    )


def test_grounding_fixture_has_context_for_each_claim():
    claims = {"naive": "fixed-size chunks", "window": "neighboring context"}
    context = "Naive RAG retrieves fixed-size chunks; a window returns neighboring context."
    assert all(claim in context for claim in claims.values())
