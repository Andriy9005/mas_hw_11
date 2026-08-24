from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import pytest
from deepeval.test_case import ToolCall

ROOT = Path(__file__).resolve().parents[1]


def load_golden_dataset() -> list[dict[str, str]]:
    return json.loads((ROOT / "tests" / "golden_dataset.json").read_text(encoding="utf-8"))


def require_live_evals() -> None:
    if os.getenv("RUN_LIVE_EVALS") != "1":
        pytest.skip("Set RUN_LIVE_EVALS=1 to run API-backed agent and judge evaluations.")
    if not os.getenv("OPENAI_API_KEY"):
        pytest.skip("OPENAI_API_KEY is required for live DeepEval tests.")


def message_text(result: dict[str, Any]) -> str:
    messages = result.get("messages", [])
    if not messages:
        return ""
    content = getattr(messages[-1], "content", "")
    return content if isinstance(content, str) else json.dumps(content, ensure_ascii=False, default=str)


def tool_calls_from_result(result: dict[str, Any]) -> list[ToolCall]:
    calls: list[ToolCall] = []
    for message in result.get("messages", []):
        for call in getattr(message, "tool_calls", []) or []:
            calls.append(ToolCall(name=call.get("name", ""), input_parameters=call.get("args", {})))
    return calls


def proposed_report(result: dict[str, Any]) -> str:
    """Extract the HITL-gated save_report content without writing a file."""
    for interrupt in result.get("__interrupt__", []) or []:
        value = getattr(interrupt, "value", {})
        for action in value.get("action_requests", []) if isinstance(value, dict) else []:
            if action.get("name") == "save_report":
                args = action.get("arguments") or action.get("args") or {}
                return str(args.get("content", ""))
    return message_text(result)
