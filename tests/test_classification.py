
from pathlib import Path

from src.datasets import load_tickets


PROJECT_ROOT = Path(__file__).resolve().parent.parent
PROMPTS_DIR = PROJECT_ROOT / "prompts"


def test_classification_dataset_contains_15_tickets():
    tickets = load_tickets()
    assert len(tickets) == 15


def test_all_tickets_have_required_fields():
    tickets = load_tickets()

    for ticket in tickets:
        assert "id" in ticket
        assert "category" in ticket
        assert "priority" in ticket


def test_ticket_categories_are_valid():
    tickets = load_tickets()
    allowed_categories = {"Billing", "Technical", "Account"}

    for ticket in tickets:
        assert ticket["category"] in allowed_categories


def test_ticket_priorities_are_valid():
    tickets = load_tickets()
    allowed_priorities = {"High", "Medium", "Low"}

    for ticket in tickets:
        assert ticket["priority"] in allowed_priorities


def test_all_three_classification_prompts_exist():
    for version in ("v1", "v2", "v3"):
        prompt_file = PROMPTS_DIR / f"classification_{version}.txt"

        assert prompt_file.exists()
        assert prompt_file.read_text(encoding="utf-8").strip()


def test_few_shot_prompt_contains_examples():
    prompt_file = PROMPTS_DIR / "classification_v3.txt"
    prompt = prompt_file.read_text(encoding="utf-8").lower()

    assert "billing" in prompt
    assert "technical" in prompt
    assert "account" in prompt
