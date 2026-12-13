from typing import Literal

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