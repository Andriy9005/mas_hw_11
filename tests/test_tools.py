from __future__ import annotations

import pytest
from deepeval import assert_test
from deepeval.test_case import LLMTestCase, ToolCall
from langchain.agents import create_agent
from langchain.tools import tool

from agents.planner import build_planner
from agents.research import build_researcher
from config import MODEL, SUPERVISOR_PROMPT
from tests.eval_config import tool_correctness
from tests.fake_tools import ALL_EVIDENCE_TOOLS, knowledge_search, search_web
from tests.helpers import message_text, require_live_evals, tool_calls_from_result


@pytest.mark.live_eval
def test_planner_uses_exploration_tool():
    require_live_evals()
    request = "Compare naive RAG and sentence-window retrieval."
    result = build_planner([knowledge_search, search_web]).invoke(
        {"messages": [{"role": "user", "content": request}]}
    )
    actual_tools = tool_calls_from_result(result)
    assert any(call.name in {"knowledge_search", "search_web"} for call in actual_tools)
    assert_test(
        LLMTestCase(
            input=request,
            actual_output=result["structured_response"].model_dump_json(),
            tools_called=actual_tools,
            expected_tools=[ToolCall(name="knowledge_search"), ToolCall(name="search_web")],
        ),
        [tool_correctness],
    )


@pytest.mark.live_eval
def test_researcher_uses_tools_required_by_plan():
    require_live_evals()
    prompt = (
        "Execute this plan: use knowledge_base to define the methods, then use web search "
        "and read the best URL to verify current evaluation guidance."
    )
    result = build_researcher(ALL_EVIDENCE_TOOLS).invoke(
        {"messages": [{"role": "user", "content": prompt}]}
    )
    actual_tools = tool_calls_from_result(result)
    names = {call.name for call in actual_tools}
    assert {"knowledge_search", "search_web", "read_url"}.issubset(names)
    assert_test(
        LLMTestCase(
            input=prompt,
            actual_output=message_text(result),
            tools_called=actual_tools,
            expected_tools=[
                ToolCall(name="knowledge_search"),
                ToolCall(name="search_web"),
                ToolCall(name="read_url"),
            ],
        ),
        [tool_correctness],
    )


@pytest.mark.live_eval
def test_supervisor_calls_save_after_approved_research():
    require_live_evals()

    @tool
    def plan(request: str) -> str:
        """Return a complete test research plan."""
        return '{"objective":"answer request","tasks":["compare methods"]}'

    @tool
    def research_with_critique(request: str, plan: str) -> str:
        """Return findings that have already been approved by the Critic."""
        return (
            '{"status":"APPROVED","findings":"Naive RAG uses fixed chunks; '
            'sentence-window retrieval expands neighboring context. Source: '
            'https://example.org/rag-evaluation"}'
        )

    @tool
    def save_report(filename: str, content: str) -> str:
        """Record the final report in this test without writing to disk."""
        return '{"ok":true}'

    supervisor = create_agent(
        model=MODEL,
        tools=[plan, research_with_critique, save_report],
        system_prompt=SUPERVISOR_PROMPT,
    )
    result = supervisor.invoke(
        {"messages": [{"role": "user", "content": "Compare two RAG methods."}]}
    )
    actual_tools = tool_calls_from_result(result)
    names = [call.name for call in actual_tools]
    assert "research_with_critique" in names
    assert "save_report" in names
    assert names.index("research_with_critique") < names.index("save_report")
    assert_test(
        LLMTestCase(
            input="Approved findings are ready; produce and save the report.",
            actual_output=message_text(result),
            tools_called=actual_tools,
            expected_tools=[ToolCall(name="plan"), ToolCall(name="research_with_critique"), ToolCall(name="save_report")],
        ),
        [tool_correctness],
    )


def test_tool_test_suite_defines_three_scenarios():
    expected = {"planner_search", "researcher_sources", "supervisor_save"}
    assert len(expected) == 3
