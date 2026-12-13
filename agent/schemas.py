from typing import Literal, Optional

from pydantic import BaseModel, Field


class ClarityCheck(BaseModel):
    """Result of checking whether a hiring request can be searched as-is."""

    issue_type: Literal["none", "generic_role", "ambiguous_location", "missing_input"] = Field(
        description=(
            "'generic_role': the role could mean very different jobs (e.g. 'Engineer'). "
            "'ambiguous_location': the location could mean several places or scopes "
            "(e.g. 'Texas', or a name shared by several regions). "
            "'missing_input': the role or the location is empty. "
            "'none': anything else, including roles that are rare, niche or unusual "
            "for the location."
        )
    )
    reason: str = Field(description="One short sentence explaining the decision.")
    questions: list[str] = Field(
        description="1 to 3 short clarifying questions if issue_type is not 'none'. "
        "Empty list if issue_type is 'none'."
    )


class TitleList(BaseModel):
    """Extra job titles used when broadening a search."""

    titles: list[str] = Field(
        description="2 to 3 broader or closely related job titles that employers "
        "use for similar work."
    )


class PostingExtraction(BaseModel):
    """Facts read from ONE posting. Use only the text provided."""

    id: str = Field(description="The posting id, copied exactly from the input.")
    relevant: bool = Field(
        description="True only if the posting is for the target role or a searched "
        "title variant doing substantially the same job."
    )
    skills: list[str] = Field(
        default_factory=list,
        description="Technical skills, tools, technologies and certifications that the "
        "posting text explicitly names. Empty list if none are named.",
    )


class BatchExtraction(BaseModel):
    """One item per posting in the batch."""

    items: list[PostingExtraction]


class BriefNarrative(BaseModel):
    """Wording written by the LLM. Facts and numbers come from Python, not from here."""

    summary: str = Field(
        description="2 to 3 sentences on the market for this role and location. "
        "Use only numbers given in the facts, copied exactly."
    )
    outlook_reason: str = Field(
        description="One sentence explaining the given hiring outlook label, "
        "using only numbers given in the facts."
    )


class Insight(BaseModel):
    text: str
    confidence: Literal["High", "Medium", "Low"]
    postings: int = Field(description="Number of postings behind this insight")


class SalaryBand(BaseModel):
    currency: str
    period: str
    low: int
    high: int
    postings_with_pay: int


class Recommendations(BaseModel):
    job_title: str
    salary_band: Optional[SalaryBand] = None
    top_skills: list[str] = Field(default_factory=list)
    basis: str


class HiringOutlook(BaseModel):
    outlook: Literal["Favourable", "Competitive", "Hard to fill"]
    reason: str


class QuestionAnswer(BaseModel):
    question: str
    answer: str


class RunNotes(BaseModel):
    questions_and_answers: list[QuestionAnswer] = Field(default_factory=list)
    postings_fetched: int
    postings_analysed: int
    postings_relevant: int
    notes: list[str] = Field(default_factory=list)


class MarketBrief(BaseModel):
    role: str
    location: str
    summary: str
    insights: list[Insight]
    recommendations: Recommendations
    hiring_outlook: HiringOutlook
    run_notes: RunNotes