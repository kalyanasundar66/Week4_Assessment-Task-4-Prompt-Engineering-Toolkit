
import pytest
from pydantic import ValidationError

from src.schemas import ResumeExtraction


def test_valid_resume_extraction():
    resume = ResumeExtraction(
        name="John Smith",
        skills=["Python", "SQL"],
        years_experience=3
    )

    assert resume.name == "John Smith"
    assert resume.skills == ["Python", "SQL"]
    assert resume.years_experience == 3


def test_resume_with_missing_experience():
    resume = ResumeExtraction(
        name="Jane Smith",
        skills=["Python"]
    )

    assert resume.years_experience is None


def test_invalid_name_type():
    with pytest.raises(ValidationError):
        ResumeExtraction(
            name=123,
            skills=["Python"],
            years_experience=3
        )


def test_invalid_skills_type():
    with pytest.raises(ValidationError):
        ResumeExtraction(
            name="John Smith",
            skills="Python",
            years_experience=3
        )


def test_invalid_experience_type():
    with pytest.raises(ValidationError):
        ResumeExtraction(
            name="John Smith",
            skills=["Python"],
            years_experience="many"
        )
