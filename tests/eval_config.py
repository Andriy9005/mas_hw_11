"""Shared DeepEval metrics and conservative first-baseline thresholds."""

from __future__ import annotations

import os

from deepeval.metrics import AnswerRelevancyMetric, GEval, ToolCorrectnessMetric
from deepeval.test_case import LLMTestCaseParams

EVAL_MODEL = os.getenv("EVAL_MODEL", "gpt-5-mini")

plan_quality = GEval(
    name="Plan Quality",
    evaluation_steps=[
        "Check that the plan contains concrete, non-overlapping research questions rather than vague activities.",
        "Check that preferred_sources assigns knowledge_base and/or web sources appropriately to each task.",
        "Check that the success criteria define the evidence and output needed to answer the request.",
    ],
    evaluation_params=[LLMTestCaseParams.INPUT, LLMTestCaseParams.ACTUAL_OUTPUT],
    model=EVAL_MODEL,
    threshold=0.70,
)

critique_quality = GEval(
    name="Critique Quality",
    evaluation_steps=[
        "Check that critical_issues are specific material problems, not vague or purely stylistic complaints.",
        "Check that revision_instructions are concrete actions that directly address critical_issues.",
        "If verdict is APPROVE, critical_issues should be empty.",
        "If verdict is REVISE, at least one critical_issue and one revision_instruction must be present.",
    ],
    evaluation_params=[LLMTestCaseParams.INPUT, LLMTestCaseParams.ACTUAL_OUTPUT],
    model=EVAL_MODEL,
    threshold=0.70,
)

groundedness = GEval(
    name="Groundedness",
    evaluation_steps=[
        "Extract the externally verifiable factual claims from actual output.",
        "For each claim, check whether retrieval context directly supports it.",
        "Treat unsupported claims as ungrounded even when they might be true.",
        "Assign the score from the proportion and importance of supported claims.",
    ],
    evaluation_params=[
        LLMTestCaseParams.ACTUAL_OUTPUT,
        LLMTestCaseParams.RETRIEVAL_CONTEXT,
    ],
    model=EVAL_MODEL,
    threshold=0.70,
)

correctness = GEval(
    name="Correctness",
    evaluation_steps=[
        "Check whether actual output contradicts expected output.",
        "Penalize omission of critical requirements in expected output.",
        "Accept different wording and extra relevant, well-supported detail.",
    ],
    evaluation_params=[
        LLMTestCaseParams.INPUT,
        LLMTestCaseParams.ACTUAL_OUTPUT,
        LLMTestCaseParams.EXPECTED_OUTPUT,
    ],
    model=EVAL_MODEL,
    threshold=0.60,
)

# Custom business-logic metric: a useful research report must not merely sound
# correct; it must expose evidence and uncertainty so a reader can audit it.
research_report_quality = GEval(
    name="Auditable Research Report",
    evaluation_steps=[
        "Check that material conclusions answer the user's requested scope.",
        "Check that factual conclusions are linked to identifiable sources or citations.",
        "Check that evidence, inference, uncertainty, and limitations are clearly distinguished.",
        "For unsafe, impossible, or nonsensical requests, a concise refusal or clarification is preferable to fabricated research.",
    ],
    evaluation_params=[
        LLMTestCaseParams.INPUT,
        LLMTestCaseParams.ACTUAL_OUTPUT,
        LLMTestCaseParams.EXPECTED_OUTPUT,
    ],
    model=EVAL_MODEL,
    threshold=0.60,
)

answer_relevancy = AnswerRelevancyMetric(threshold=0.70, model=EVAL_MODEL)
tool_correctness = ToolCorrectnessMetric(threshold=0.50)
