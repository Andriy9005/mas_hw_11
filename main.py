from __future__ import annotations
import json
import uuid
from langgraph.types import Command
from supervisor import build_supervisor
from config import GRAPH_RECURSION_LIMIT


def print_messages(result):
    for msg in result.get("messages", [])[-2:]:
        if getattr(msg, "type", "") == "ai" and getattr(msg, "content", None):
            print("\nSupervisor:", msg.content)


def get_interrupt(result):
    interrupts = result.get("__interrupt__", [])
    return interrupts[0] if interrupts else None


def show_action(interrupt):
    value = interrupt.value
    requests = value.get("action_requests", []) if isinstance(value, dict) else []
    if not requests:
        print("\nHITL: write operation requires approval.")
        return None
    action = requests[0]
    args = action.get("arguments") or action.get("args") or {}
    print("\n=== HITL: proposed report ===")
    print("File:", args.get("filename", "report.md"))
    content = args.get("content", "")
    print("Preview:\n", content[:4000])
    if len(content) > 4000:
        print("\n...[preview truncated]...")
    return action


def hitl_decision(action):
    while True:
        choice = input("\nDecision [approve/edit/reject]: ").strip().lower()
        if choice == "approve":
            return {"decisions": [{"type": "approve"}]}
        if choice == "edit":
            feedback = input("What should be changed or added? ").strip()
            # Rejecting with revision feedback lets Supervisor rewrite and propose save_report again.
            return {"decisions": [{"type": "reject", "message": f"User requested edits before saving: {feedback}. Revise the report and call save_report again."}]}
        if choice == "reject":
            return {"decisions": [{"type": "reject", "message": "User rejected saving this report. Do not save it."}]}
        print("Please enter approve, edit, or reject.")


def run_turn(agent, user_text, thread_id):
    cfg = {"configurable": {"thread_id": thread_id}, "recursion_limit": GRAPH_RECURSION_LIMIT}
    result = agent.invoke({"messages": [{"role": "user", "content": user_text}]}, config=cfg)
    while True:
        interrupt = get_interrupt(result)
        if not interrupt:
            print_messages(result)
            return
        action = show_action(interrupt)
        result = agent.invoke(Command(resume=hitl_decision(action)), config=cfg)


def main():
    agent = build_supervisor()
    thread_id = str(uuid.uuid4())
    print("HW-9 Research Supervisor — evaluator-optimizer + HITL")
    print("Type 'exit' to quit.\n")
    while True:
        request = input("You: ").strip()
        if request.lower() in {"exit", "quit"}:
            break
        if request:
            run_turn(agent, request, thread_id)

if __name__ == "__main__":
    main()
