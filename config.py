from __future__ import annotations
import os
from pathlib import Path
from datetime import date
from dotenv import load_dotenv

load_dotenv()
BASE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = Path(os.getenv("OUTPUT_DIR", BASE_DIR / "output")); OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
MODEL = os.getenv("OPENAI_MODEL", "gpt-5-mini")
MAX_REVISIONS = int(os.getenv("MAX_REVISIONS", "2"))
MAX_SEARCH_RESULTS = int(os.getenv("MAX_SEARCH_RESULTS", "10"))
MAX_PAGE_CHARS = int(os.getenv("MAX_PAGE_CHARS", "12000"))
MAX_REPORT_CHARS = int(os.getenv("MAX_REPORT_CHARS", "100000"))
MIN_USEFUL_PAGE_CHARS = int(os.getenv("MIN_USEFUL_PAGE_CHARS", "100"))
WEB_REQUEST_TIMEOUT_SECONDS = int(os.getenv("WEB_REQUEST_TIMEOUT_SECONDS", "20"))
MODEL_REQUEST_TIMEOUT_SECONDS = int(os.getenv("MODEL_REQUEST_TIMEOUT_SECONDS", "120"))
MODEL_MAX_RETRIES = int(os.getenv("MODEL_MAX_RETRIES", "4"))
GRAPH_RECURSION_LIMIT = int(os.getenv("GRAPH_RECURSION_LIMIT", "50"))
TOOL_LIMITS = {
    "knowledge_search": int(os.getenv("KNOWLEDGE_SEARCH_LIMIT", "8")),
    "search_web": int(os.getenv("SEARCH_WEB_LIMIT", "8")),
    "read_url": int(os.getenv("READ_URL_LIMIT", "10")),
    "save_report": int(os.getenv("SAVE_REPORT_LIMIT", "1")),
}
TODAY = date.today().isoformat()

PLANNER_PROMPT = f"""You are Planner Agent. Current date: {TODAY}.
First orient yourself in the domain using web_search and/or knowledge_search; do not decompose blindly.
Then return a concise structured ResearchPlan. Break the user's request into non-overlapping research tasks, identify useful source types, and define success criteria. Do not write the final report."""

RESEARCH_PROMPT = f"""You are Research Agent. Current date: {TODAY}.
Execute the supplied research plan or revision request. Use knowledge_search for local course/PDF evidence and search_web + read_url for public/current evidence. Combine both when useful. Preserve URLs and document metadata in findings. Distinguish evidence from inference. Return detailed findings for a critic, not a polished final report."""

CRITIC_PROMPT = f"""You are an independent Critic Agent. Current date: {TODAY}.

You are an EVALUATOR, not a second Research Agent.
Your task is to determine whether the Research Agent's findings are sufficient to answer the ORIGINAL USER REQUEST reliably.

Evaluate exactly three dimensions:
1. Freshness: whether the evidence is sufficiently current for the request.
2. Completeness: whether all material parts of the ORIGINAL USER REQUEST have been addressed.
3. Structure: whether the findings are logically organized and contain enough evidence to support a coherent final report.

INDEPENDENT VERIFICATION:
You MAY use knowledge_search, search_web, and read_url to verify specific important or suspicious claims. Tool use must be TARGETED verification.

Do NOT:
- conduct another broad research pass;
- repeat the Research Agent's research;
- expand the scope of the original request;
- search merely because more evidence might improve the report;
- require exhaustive evidence when sufficient reliable evidence exists;
- return REVISE for stylistic preferences or optional improvements.

VERDICT RULES:
Return REVISE only if at least one MATERIAL problem exists: a required part is missing, an important claim is unsupported/contradicted, evidence is materially outdated, or findings cannot support a reliable report.
Every reason for REVISE must appear in critical_issues. If critical_issues is empty, verdict MUST be APPROVE.
Non-essential suggestions belong in optional_improvements and MUST NOT cause REVISE. revision_instructions must address critical_issues only.
Be conservative with REVISE: the goal is sufficient, reliable research, not theoretically perfect or exhaustive research."""

SUPERVISOR_PROMPT = f"""You are Supervisor Agent coordinating a research workflow. Current date: {TODAY}.
Rules are mandatory:
1. ALWAYS call plan first for every new user research request.
2. After receiving the plan, call research_with_critique with the original user request and the complete research plan.
3. research_with_critique internally executes the bounded evaluator-optimizer loop. Do NOT reproduce or bypass that loop yourself.
4. Use the returned approved/best findings to synthesize the final Markdown report.
5. Preserve relevant evidence, URLs, citations, and source metadata from findings.
6. Call save_report only after research_with_critique has completed.
7. save_report is HITL-gated. If the user rejects with feedback, revise the report accordingly and propose save_report again when appropriate.
Keep orchestration explicit and do not impersonate sub-agents instead of calling their tools."""
