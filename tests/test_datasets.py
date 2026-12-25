
import json
from pathlib import Path


def load_json(path):
    with open(path, "r", encoding="utf-8") as file:
        return json.load(file)


def test_golden_tickets_count():
    tickets = load_json("data/golden_tickets.json")
    assert len(tickets) == 15


def test_ticket_categories():
    tickets = load_json("data/golden_tickets.json")

    allowed = {"Billing", "Technical", "Account"}

    for ticket in tickets:
        assert ticket["category"] in allowed


def test_resume_dataset_count():
    resumes = load_json("data/resume_paragraphs.json")
    assert len(resumes) == 5


def test_resume_expected_fields():
    resumes = load_json("data/resume_paragraphs.json")

    for resume in resumes:
        assert "id" in resume
        assert "paragraph" in resume
        assert "expected" in resume

        assert "name" in resume["expected"]
        assert "skills" in resume["expected"]
        assert "years_experience" in resume["expected"]


def test_bad_prompt_count():
    prompts = load_json("prompts/bad_prompts.json")
    assert len(prompts) == 3


def test_all_classification_prompts_exist():
    for version in ["v1", "v2", "v3"]:
        path = Path(f"prompts/classification_{version}.txt")
        assert path.exists()
        assert path.read_text(encoding="utf-8").strip()
