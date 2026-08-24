from __future__ import annotations
import json
from langchain.agents import create_agent
from langchain.agents.middleware import HumanInTheLoopMiddleware
from langchain.tools import tool
from langgraph.checkpoint.memory import InMemorySaver
from agents import build_planner, build_researcher, build_critic
from config import MODEL, SUPERVISOR_PROMPT, MAX_REVISIONS
from tools import AgentToolState, build_tools


def _message_text(result: dict) -> str:
    messages = result.get("messages", [])
    if not messages:
        return ""
    content = messages[-1].content
    if isinstance(content, str):
        return content
    return json.dumps(content, ensure_ascii=False, default=str)


def build_supervisor():
    # Separate state per sub-agent. Critic gets a deliberately smaller
    # verification budget so it cannot turn into a second broad researcher.
    planner_tools = build_tools(AgentToolState(verbose=True))[:2]
    researcher_tools = build_tools(AgentToolState(verbose=True))[:3]
    critic_tools = build_tools(AgentToolState(
        verbose=True,
        tool_limits={"knowledge_search": 3, "search_web": 3, "read_url": 4},
    ))[:3]
    supervisor_tools = build_tools(AgentToolState(verbose=True))
    save_report = supervisor_tools[3]

    planner = build_planner(planner_tools)
    researcher = build_researcher(researcher_tools)
    critic = build_critic(critic_tools)

    @tool
    def plan(request: str) -> str:
        """Run Planner Agent and return a structured research plan."""
        result = planner.invoke({"messages": [{"role": "user", "content": request}]})
        structured = result.get("structured_response")
        return _message_text(result) if structured is None else structured.model_dump_json(indent=2)

    @tool
    def research_with_critique(request: str, plan: str) -> str:
        """Run a bounded Researcher -> Critic evaluator-optimizer loop."""
        initial_request = f"""ORIGINAL USER REQUEST:\n{request}\n\nRESEARCH PLAN:\n{plan}\n\nExecute the research plan. Return detailed evidence-rich findings for evaluation, not a polished final report."""
        research_result = researcher.invoke({"messages": [{"role": "user", "content": initial_request}]})
        findings = _message_text(research_result)
        last_critique = None
        revision_rounds = 0

        # One initial critique plus at most MAX_REVISIONS optimization rounds.
        for iteration in range(MAX_REVISIONS + 1):
            critique_request = f"""ORIGINAL USER REQUEST:\n{request}\n\nRESEARCH FINDINGS:\n{findings}\n\nEvaluate whether these findings are sufficient to answer the ORIGINAL USER REQUEST. Do not perform another broad research pass; use tools only for targeted independent verification."""
            critique_result = critic.invoke({"messages": [{"role": "user", "content": critique_request}]})
            critique = critique_result.get("structured_response")

            if critique is None:
                return json.dumps({
                    "status": "UNSTRUCTURED_CRITIQUE",
                    "revision_rounds": revision_rounds,
                    "findings": findings,
                    "critic_output": _message_text(critique_result),
                }, ensure_ascii=False, indent=2)

            last_critique = critique

            # Defensive consistency rule: optional improvements can never force a revision.
            if critique.verdict == "APPROVE" or not critique.critical_issues:
                return json.dumps({
                    "status": "APPROVED",
                    "revision_rounds": revision_rounds,
                    "findings": findings,
                    "critique": critique.model_dump(),
                }, ensure_ascii=False, indent=2)

            if iteration >= MAX_REVISIONS:
                break

            revision_rounds += 1
            feedback = critique.model_dump_json(indent=2)
            revision_request = f"""ORIGINAL USER REQUEST:\n{request}\n\nPREVIOUS FINDINGS:\n{findings}\n\nCRITIC FEEDBACK:\n{feedback}\n\nRevise the PREVIOUS FINDINGS only to address critical_issues and revision_instructions. Do NOT restart research from scratch. Preserve useful evidence, do not broaden scope, ignore optional_improvements unless required to resolve a critical issue, and use tools only where additional evidence is actually required. Return the complete revised findings."""
            research_result = researcher.invoke({"messages": [{"role": "user", "content": revision_request}]})
            findings = _message_text(research_result)

        # Hard stop: return the best available findings even if the critic still wants revision.
        return json.dumps({
            "status": "MAX_REVISIONS_REACHED",
            "revision_rounds": revision_rounds,
            "findings": findings,
            "critique": last_critique.model_dump() if last_critique else None,
        }, ensure_ascii=False, indent=2)

    middleware = [
        HumanInTheLoopMiddleware(
            interrupt_on={
                "save_report": {
                    "allowed_decisions": ["approve", "edit", "reject"],
                    "description": "Review the proposed Markdown report before it is written to disk.",
                }
            },
            description_prefix="Report write requires approval",
        )
    ]

    return create_agent(
        model=MODEL,
        tools=[plan, research_with_critique, save_report],
        system_prompt=SUPERVISOR_PROMPT,
        middleware=middleware,
        checkpointer=InMemorySaver(),
    )
