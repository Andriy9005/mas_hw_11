from __future__ import annotations
from typing import Literal
from pydantic import BaseModel, Field

class ResearchTask(BaseModel):
    id: int = Field(description="Sequential task number")
    question: str = Field(description="Specific research question to answer")
    preferred_sources: list[Literal["knowledge_base", "web"]] = Field(default_factory=list)
    rationale: str = Field(description="Why this task is needed")

class ResearchPlan(BaseModel):
    objective: str
    domain_summary: str = Field(description="Short domain orientation based on preliminary search")
    tasks: list[ResearchTask]
    success_criteria: list[str]

class CritiqueResult(BaseModel):
    verdict: Literal["APPROVE", "REVISE"]
    freshness: str = Field(description="Assessment of whether the evidence is sufficiently current")
    completeness: str = Field(description="Coverage of the ORIGINAL USER REQUEST")
    structure: str = Field(description="Whether findings are organized well enough to support the final report")
    verified_claims: list[str] = Field(default_factory=list)
    critical_issues: list[str] = Field(
        default_factory=list,
        description="Material problems that prevent approval",
    )
    optional_improvements: list[str] = Field(
        default_factory=list,
        description="Non-essential improvements that MUST NOT trigger REVISE",
    )
    revision_instructions: list[str] = Field(
        default_factory=list,
        description="Concrete instructions addressing critical_issues only",
    )
