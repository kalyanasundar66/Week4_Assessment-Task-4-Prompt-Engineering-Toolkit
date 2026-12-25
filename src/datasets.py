
import json
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"


def load_json(filename: str) -> Any:
    """Load a JSON dataset from the project's data directory."""
    file_path = DATA_DIR / filename

    if not file_path.exists():
        raise FileNotFoundError(f"Dataset not found: {file_path}")

    with open(file_path, "r", encoding="utf-8") as file:
        return json.load(file)


def load_tickets() -> list[dict]:
    """Load the 15 golden support tickets."""
    tickets = load_json("golden_tickets.json")

    if not isinstance(tickets, list):
        raise ValueError("Golden tickets dataset must be a JSON list.")

    return tickets


def load_resumes() -> list[dict]:
    """Load the five resume paragraphs and expected outputs."""
    resumes = load_json("resume_paragraphs.json")

    if not isinstance(resumes, list):
        raise ValueError("Resume dataset must be a JSON list.")

    return resumes


def load_word_problems() -> list[dict]:
    """Load the word-problem dataset."""
    problems = load_json("word_problems.json")

    if not isinstance(problems, list):
        raise ValueError("Word problems dataset must be a JSON list.")

    return problems
