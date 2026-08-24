from langchain.agents import create_agent
from config import MODEL, CRITIC_PROMPT
from schemas import CritiqueResult

def build_critic(tools):
    return create_agent(model=MODEL, tools=tools, system_prompt=CRITIC_PROMPT, response_format=CritiqueResult)
