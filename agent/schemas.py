from pydantic import BaseModel, Field


class ClarityCheck(BaseModel):
    """Result of checking whether a hiring request can be searched as-is."""

    is_clear: bool = Field(
        description="True if the role and location are specific enough to search."
    )
    reason: str = Field(description="One short sentence explaining the decision.")
    questions: list[str] = Field(
        description="1 to 3 short clarifying questions if the request is unclear. "
        "Empty list if the request is clear."
    )