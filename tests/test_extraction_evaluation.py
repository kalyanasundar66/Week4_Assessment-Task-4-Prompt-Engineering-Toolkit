
from src.extraction_evaluation import (
    normalize,
    calculate_skill_metrics
)


def test_normalize_text():
    assert normalize(" Python ") == "python"


def test_perfect_skill_match():
    result = calculate_skill_metrics(
        ["Python", "SQL"],
        ["Python", "SQL"]
    )

    assert result["precision"] == 100.0
    assert result["recall"] == 100.0


def test_extra_predicted_skill():
    result = calculate_skill_metrics(
        ["Python", "SQL"],
        ["Python", "SQL", "Docker"]
    )

    assert result["precision"] == 66.67
    assert result["recall"] == 100.0


def test_missing_predicted_skill():
    result = calculate_skill_metrics(
        ["Python", "SQL", "Docker"],
        ["Python", "SQL"]
    )

    assert result["precision"] == 100.0
    assert result["recall"] == 66.67


def test_no_predicted_skills():
    result = calculate_skill_metrics(
        ["Python", "SQL"],
        []
    )

    assert result["precision"] == 0
    assert result["recall"] == 0
