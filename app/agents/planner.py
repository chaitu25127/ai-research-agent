from pydantic import BaseModel,Field
from app.llm.model import get_llm
from app.prompts.research_prompts import (
    research_prompt
)

llm = get_llm()


class ResearchPlanner(BaseModel):
    topic : str = Field(
        description="Main research topic."
    )

    research_questions : list[str] = Field(
        description = "List of research questions related to the topic."
    )

    keywords : list[str]=Field(
        description = "List of relevant search keywords."
    )

    expected_sources : list[str] = Field(
        description = "List of suitable source types for research."
    )


def generate_research_plan():
    llm = get_llm()

    # method="json_schema" is used instead of the default "function_calling"
    # because gpt-oss-20b on Groq intermittently fails tool-call schema
    # validation (drops required keys, e.g. "keywords"/"expected_sources").
    structued_llm = llm.with_structured_output(ResearchPlanner, method="json_schema")

    planner = research_prompt | structued_llm

    return planner

def create_research_plan(topic : str):
    planner = generate_research_plan()

    research_plan = planner.invoke({"topic":topic})

    return research_plan

