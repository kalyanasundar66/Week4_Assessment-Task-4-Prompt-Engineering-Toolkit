import json
from pathlib import Path

from src.llm_client import generate_response

PROMPT_DIR = Path("prompts")


def load_prompt(version: str) -> str:
    prompt_file = PROMPT_DIR / f"classification_{version}.txt"

    with open(prompt_file, "r", encoding="utf-8") as file:
        return file.read()


def classify_ticket(ticket: str, version: str) -> dict:
    """
    Classify one support ticket using v1, v2 or v3.
    """

    template = load_prompt(version)
    prompt = template.replace("{ticket}", ticket)

    response = generate_response(
        prompt=prompt,
        temperature=0.0,
        json_mode=True
    )

    try:
        result = json.loads(response)

        if not isinstance(result, dict):
            raise ValueError("Response is not a JSON object")

        category = result.get("category")
        priority = result.get("priority")

        if isinstance(category, str):
            category = category.strip().title()

        if isinstance(priority, str):
            priority = priority.strip().title()

        if category not in ["Billing", "Technical", "Account"]:
            raise ValueError("Invalid category")

        if priority not in ["High", "Medium", "Low"]:
            raise ValueError("Invalid priority")

        return {
            "category": category,
            "priority": priority
        }

    except (json.JSONDecodeError, ValueError, AttributeError) as error:
        print("\nCLASSIFICATION ERROR")
        print(f"Error: {error}")
        print(f"Raw model response: {response!r}\n")

        return {
            "category": None,
            "priority": None
        }