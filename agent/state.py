import operator
from typing import Annotated, Optional, TypedDict

from pydantic import BaseModel, Field


class SearchPlan(BaseModel):
    """What the agent will search for. Produced in the 'plan' step."""

    title_variants: list[str] = Field(
        description="Alternative job titles to search, e.g. ['data analyst', 'business analyst']"
    )
    where: str = Field(description="City or region to search in")
    country: str = Field(description="Two-letter country code, e.g. 'in' or 'us'")
    max_days_old: int = Field(default=30, description="Only postings newer than this")
    target_postings: int = Field(default=200, description="How many postings to aim for")


class AgentState(TypedDict, total=False):
    # Step 1: intake (what the user asked for)
    role: str
    location: str
    seniority: Optional[str]
    work_mode: Optional[str]  # remote / on-site / hybrid
    currency: Optional[str]

    # Step 2: clarification (human in the loop)
    clarifying_questions: list[str]
    clarifying_answers: dict[str, str]

    # Step 3: plan and fetch
    search_plan: dict
    postings: list[dict]
    broaden_attempts: int  # 0, 1, 2: the retry counter for thin results
    last_fetch_api_failed: bool  # the last pass failed only because the API errored
    api_retries: int  # retries of an unchanged search after API errors

    # Step 4: analysis
    batch_analyses: Annotated[list[dict], operator.add]
    merged_analysis: dict

    # Step 5: final output
    brief: dict

    # Across all steps
    run_notes: Annotated[list[str], operator.add]  # assumptions and notes for the brief
    errors: Annotated[list[str], operator.add]  # API failures and similar