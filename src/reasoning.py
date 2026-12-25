
import json
import re
from pathlib import Path

from src.llm_client import generate_response


DATA_FILE = Path("data/word_problems.json")
RESULTS_FILE = Path("results/reasoning_results.json")


def load_problems():
    """Load the word problems from the JSON dataset."""
    with open(DATA_FILE, "r", encoding="utf-8") as file:
        return json.load(file)


def extract_answer(response):
    """Extract a decimal or fraction from the FINAL ANSWER line."""

    if not response:
        return None

    lines = response.strip().splitlines()
    final_line = None

    for line in reversed(lines):
        if "final answer" in line.lower():
            final_line = line
            break

    if final_line is None:
        return None

    answer_text = re.split(
        r"final answer\s*:",
        final_line,
        flags=re.IGNORECASE
    )[-1].strip()

    # Extract fractions such as 3/8 or -3/8.
    fraction_match = re.search(
        r"(-?\d+)\s*/\s*(\d+)",
        answer_text
    )

    if fraction_match:
        numerator = float(fraction_match.group(1))
        denominator = float(fraction_match.group(2))

        if denominator == 0:
            return None

        return numerator / denominator

    # Extract decimal or integer answers.
    number_match = re.search(
        r"-?\d+(?:\.\d+)?",
        answer_text
    )

    if number_match:
        return float(number_match.group())

    return None


def solve_problem(problem, step_by_step=False):
    """
    Compare two prompting approaches:
    1. Plain prompt: answer only.
    2. Step-by-step prompt: show calculation steps.
    """

    if step_by_step:
        instruction = (
            "Think step by step.\n"
            "Show the calculation steps briefly.\n"
            "Check your calculation.\n"
        )
    else:
        instruction = (
            "Reply with the answer only, no working.\n"
        )

    prompt = (
        f"{problem}\n"
        f"{instruction}"
        "End with a line: FINAL ANSWER: <number>"
    )

    return generate_response(
        prompt=prompt,
        temperature=0.0
    )


def evaluate_reasoning():
    """Evaluate plain and step-by-step prompting on the same problems."""

    problems = load_problems()
    results = []

    for item in problems:
        print(f"\nEvaluating {item['id']}...")

        # Plain prompt.
        plain_response = solve_problem(
            item["problem"],
            step_by_step=False
        )

        # Step-by-step prompt.
        step_response = solve_problem(
            item["problem"],
            step_by_step=True
        )

        plain_answer = extract_answer(plain_response)
        step_answer = extract_answer(step_response)

        expected = float(item["expected_answer"])

        plain_correct = (
            plain_answer is not None
            and abs(plain_answer - expected) < 0.001
        )

        step_correct = (
            step_answer is not None
            and abs(step_answer - expected) < 0.001
        )

        result = {
            "id": item["id"],
            "problem": item["problem"],
            "expected_answer": expected,
            "plain_answer": plain_answer,
            "step_by_step_answer": step_answer,
            "plain_correct": plain_correct,
            "step_by_step_correct": step_correct,
            "plain_response": plain_response,
            "step_by_step_response": step_response
        }

        results.append(result)

        print(
            f"{item['id']}: "
            f"Plain={plain_answer}, "
            f"Step-by-step={step_answer}, "
            f"Expected={expected}"
        )

    total = len(results)

    if total == 0:
        print("No problems found in the dataset.")
        return

    plain_correct_count = sum(
        item["plain_correct"] for item in results
    )

    step_correct_count = sum(
        item["step_by_step_correct"] for item in results
    )

    report = {
        "total": total,
        "plain_correct": plain_correct_count,
        "plain_accuracy": round(
            plain_correct_count / total * 100, 2
        ),
        "step_by_step_correct": step_correct_count,
        "step_by_step_accuracy": round(
            step_correct_count / total * 100, 2
        ),
        "details": results
    }

    RESULTS_FILE.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with open(RESULTS_FILE, "w", encoding="utf-8") as file:
        json.dump(report, file, indent=4)

    print("\n========== REASONING COMPARISON ==========")

    print(
        f"Plain: {plain_correct_count}/{total} "
        f"({report['plain_accuracy']}%)"
    )

    print(
        f"Step-by-step: {step_correct_count}/{total} "
        f"({report['step_by_step_accuracy']}%)"
    )

    print(f"\nResults saved to: {RESULTS_FILE}")


def reevaluate_saved_results():
    """
    Recalculate accuracy using previously saved responses.
    This function does not make API calls.
    """

    if not RESULTS_FILE.exists():
        print("No saved reasoning results found.")
        return

    with open(RESULTS_FILE, "r", encoding="utf-8") as file:
        report = json.load(file)

    for item in report["details"]:
        expected = float(item["expected_answer"])

        item["plain_answer"] = extract_answer(
            item["plain_response"]
        )

        item["step_by_step_answer"] = extract_answer(
            item["step_by_step_response"]
        )

        item["plain_correct"] = (
            item["plain_answer"] is not None
            and abs(item["plain_answer"] - expected) < 0.001
        )

        item["step_by_step_correct"] = (
            item["step_by_step_answer"] is not None
            and abs(item["step_by_step_answer"] - expected) < 0.001
        )

    total = len(report["details"])

    if total == 0:
        print("No saved problem results to evaluate.")
        return

    plain_correct = sum(
        item["plain_correct"] for item in report["details"]
    )

    step_correct = sum(
        item["step_by_step_correct"] for item in report["details"]
    )

    report["plain_correct"] = plain_correct
    report["plain_accuracy"] = round(
        plain_correct / total * 100, 2
    )

    report["step_by_step_correct"] = step_correct
    report["step_by_step_accuracy"] = round(
        step_correct / total * 100, 2
    )

    with open(RESULTS_FILE, "w", encoding="utf-8") as file:
        json.dump(report, file, indent=4)

    print("\n========== UPDATED REASONING RESULTS ==========")

    print(
        f"Plain: {plain_correct}/{total} "
        f"({report['plain_accuracy']}%)"
    )

    print(
        f"Step-by-step: {step_correct}/{total} "
        f"({report['step_by_step_accuracy']}%)"
    )


if __name__ == "__main__":
    evaluate_reasoning()
