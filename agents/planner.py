from langchain.agents import create_agent
from config import MODEL, PLANNER_PROMPT
from schemas import ResearchPlan

def build_planner(tools):
    return create_agent(model=MODEL, tools=tools, system_prompt=PLANNER_PROMPT, response_format=ResearchPlan)
