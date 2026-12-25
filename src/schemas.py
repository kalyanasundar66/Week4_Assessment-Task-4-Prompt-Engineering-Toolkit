from pydantic import BaseModel, Field


class ResumeExtraction(BaseModel):
    name: str = Field(
        min_length=1,
        description="Candidate's full name"
    )

    skills: list[str] = Field(
        description="List of skills found in the resume"
    )

    years_experience: float | None = Field(
        default=None,
        ge=0,
        description="Total years of professional experience"
    )