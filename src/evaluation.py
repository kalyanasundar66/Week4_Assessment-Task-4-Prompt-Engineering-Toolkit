
import json
from pathlib import Path

from src.classification import classify_ticket

DATA_PATH = Path("data/golden_tickets.json")
DEV_DATA_PATH = Path("data/classification_dev.json")
RESULTS_DIR = Path("results")

IMPROVED_VERSIONS = [
    "v1_improved",
    "v2_improved",
    "v3_improved",
]


def evaluate_dataset(data_path: Path, version: str, output_file: Path) -> dict:
    """Evaluate a prompt version against a specified dataset."""

    with open(data_path, "r", encoding="utf-8") as file:
        tickets = json.load(file)

    if not tickets:
        raise ValueError(f"No tickets found in {data_path}")

    correct = 0
    category_correct = 0
    priority_correct = 0
    results = []

    for ticket in tickets:
        prediction = classify_ticket(ticket["ticket"], version)

        is_category_correct = (
            prediction["category"] == ticket["category"]
        )
        is_priority_correct = (
            prediction["priority"] == ticket["priority"]
        )
        is_correct = is_category_correct and is_priority_correct

        category_correct += int(is_category_correct)
        priority_correct += int(is_priority_correct)
        correct += int(is_correct)

        results.append({
            "id": ticket["id"],
            "expected_category": ticket["category"],
            "predicted_category": prediction["category"],
            "expected_priority": ticket["priority"],
            "predicted_priority": prediction["priority"],
            "category_correct": is_category_correct,
            "priority_correct": is_priority_correct,
            "correct": is_correct,
        })

        print(
            f'{ticket["id"]}: '
            f'Expected=({ticket["category"]}, {ticket["priority"]}) '
            f'Predicted=({prediction["category"]}, {prediction["priority"]}) '
            f'Correct={is_correct}'
        )

    total = len(tickets)

    report = {
        "version": version,
        "dataset": data_path.name,
        "total": total,
        "correct": correct,
        "incorrect": total - correct,
        "accuracy": round(correct / total * 100, 2),
        "category_accuracy": round(category_correct / total * 100, 2),
        "priority_accuracy": round(priority_correct / total * 100, 2),
        "details": results,
    }

    RESULTS_DIR.mkdir(exist_ok=True)

    with open(output_file, "w", encoding="utf-8") as file:
        json.dump(report, file, indent=4)

    print(
        f"\n{version.upper()} Accuracy: "
        f"{correct}/{total} ({report['accuracy']}%)"
    )
    print(f"Category accuracy: {report['category_accuracy']}%")
    print(f"Priority accuracy: {report['priority_accuracy']}%")
    print(f"Saved to: {output_file}")

    return report


# --------------------------------------------------
# ORIGINAL GOLDEN DATASET EVALUATION
# --------------------------------------------------

def evaluate_version(version: str) -> dict:
    return evaluate_dataset(
        DATA_PATH,
        version,
        RESULTS_DIR / f"classification_{version}_results.json",
    )


def evaluate_all():
    reports = []

    for version in ["v1", "v2", "v3"]:
        print(f"\n{'=' * 45}")
        print(f"Evaluating {version.upper()}")
        print(f"{'=' * 45}")

        reports.append(evaluate_version(version))

    summary = [
        {
            "version": report["version"],
            "correct": report["correct"],
            "total": report["total"],
            "accuracy": report["accuracy"],
        }
        for report in reports
    ]

    with open(
        RESULTS_DIR / "classification_summary.json",
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(summary, file, indent=4)

    print("\nCLASSIFICATION COMPARISON")

    for item in summary:
        print(
            f'{item["version"]}: '
            f'{item["correct"]}/{item["total"]} '
            f'({item["accuracy"]}%)'
        )


def evaluate_improved_v1():
    return evaluate_dataset(
        DATA_PATH,
        "v1_improved",
        RESULTS_DIR / "classification_v1_improved_v4_results.json",
    )


def evaluate_improved_v2():
    return evaluate_dataset(
        DATA_PATH,
        "v2_improved",
        RESULTS_DIR / "classification_v2_improved_results.json",
    )


def evaluate_improved_v3():
    return evaluate_dataset(
        DATA_PATH,
        "v3_improved",
        RESULTS_DIR / "classification_v3_improved_results.json",
    )


# --------------------------------------------------
# NEW DEVELOPMENT DATASET EVALUATION
# --------------------------------------------------

def evaluate_development(version: str) -> dict:
    """Evaluate an improved prompt using only the development dataset."""

    output_file = (
        RESULTS_DIR / f"classification_dev_{version}_results.json"
    )

    print(f"\n{'=' * 45}")
    print(f"DEVELOPMENT EVALUATION: {version.upper()}")
    print(f"{'=' * 45}")

    return evaluate_dataset(
        DEV_DATA_PATH,
        version,
        output_file,
    )


def evaluate_all_development():
    """Evaluate all improved prompts on the development dataset."""

    reports = []

    for version in IMPROVED_VERSIONS:
        reports.append(evaluate_development(version))

    summary = [
        {
            "version": report["version"],
            "correct": report["correct"],
            "total": report["total"],
            "accuracy": report["accuracy"],
            "category_accuracy": report["category_accuracy"],
            "priority_accuracy": report["priority_accuracy"],
        }
        for report in reports
    ]

    summary_file = RESULTS_DIR / "classification_dev_summary.json"

    with open(summary_file, "w", encoding="utf-8") as file:
        json.dump(summary, file, indent=4)

    print("\nDEVELOPMENT PROMPT COMPARISON")

    for item in summary:
        print(
            f'{item["version"]}: '
            f'{item["correct"]}/{item["total"]} '
            f'({item["accuracy"]}%) | '
            f'Category: {item["category_accuracy"]}% | '
            f'Priority: {item["priority_accuracy"]}%'
        )

    print(f"\nDevelopment summary saved to: {summary_file}")

    return summary


if __name__ == "__main__":
    evaluate_all()
