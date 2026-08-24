from langchain.agents import create_agent
from config import MODEL, RESEARCH_PROMPT

def build_researcher(tools):
    return create_agent(model=MODEL, tools=tools, system_prompt=RESEARCH_PROMPT)
