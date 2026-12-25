
from pydantic import BaseModel, Field


class ResumeExtraction(BaseModel):
    name: str = Field(
        description="Candidate's full name"
    )

    skills: list[str] = Field(
        description="List of skills found in the resume"
    )

    years_experience: float | None = Field(
        default=None,
        description="Total years of professional experience"
    )
