
import json
from pathlib import Path

from src.classification import classify_ticket

DATA_PATH = Path("data/golden_tickets.json")
RESULTS_DIR = Path("results")


def evaluate_version(version: str) -> dict:
    with open(DATA_PATH, "r", encoding="utf-8") as file:
        tickets = json.load(file)

    correct = 0
    results = []

    for ticket in tickets:
        prediction = classify_ticket(
            ticket["ticket"],
            version
        )

        category_correct = (
            prediction["category"] == ticket["category"]
        )

        priority_correct = (
            prediction["priority"] == ticket["priority"]
        )

        is_correct = category_correct and priority_correct

        if is_correct:
            correct += 1

        results.append({
            "id": ticket["id"],
            "expected_category": ticket["category"],
            "predicted_category": prediction["category"],
            "expected_priority": ticket["priority"],
            "predicted_priority": prediction["priority"],
            "correct": is_correct
        })

        print(
            f'{ticket["id"]}: '
            f'Expected=({ticket["category"]}, {ticket["priority"]}) '
            f'Predicted=({prediction["category"]}, {prediction["priority"]}) '
            f'Correct={is_correct}'
        )

    accuracy = (correct / len(tickets)) * 100

    report = {
        "version": version,
        "total": len(tickets),
        "correct": correct,
        "incorrect": len(tickets) - correct,
        "accuracy": round(accuracy, 2),
        "details": results
    }

    RESULTS_DIR.mkdir(exist_ok=True)

    output_file = RESULTS_DIR / f"classification_{version}_results.json"

    with open(output_file, "w", encoding="utf-8") as file:
        json.dump(report, file, indent=4)

    print(f"\n{version.upper()} Accuracy: {correct}/{len(tickets)} ({accuracy:.2f}%)")

    return report


def evaluate_all():
    reports = []

    for version in ["v1", "v2", "v3"]:
        print(f"\n{'=' * 45}")
        print(f"Evaluating {version.upper()}")
        print(f"{'=' * 45}")

        reports.append(evaluate_version(version))

    summary = []

    for report in reports:
        summary.append({
            "version": report["version"],
            "correct": report["correct"],
            "total": report["total"],
            "accuracy": report["accuracy"]
        })

    with open(
        RESULTS_DIR / "classification_summary.json",
        "w",
        encoding="utf-8"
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
    """Evaluate improved V1 without overwriting the original results."""
    with open(DATA_PATH, "r", encoding="utf-8") as file:
        tickets = json.load(file)

    correct = 0
    results = []

    for ticket in tickets:
        prediction = classify_ticket(ticket["ticket"], "v1_improved")

        category_correct = prediction["category"] == ticket["category"]
        priority_correct = prediction["priority"] == ticket["priority"]
        is_correct = category_correct and priority_correct

        if is_correct:
            correct += 1

        results.append({
            "id": ticket["id"],
            "expected_category": ticket["category"],
            "predicted_category": prediction["category"],
            "expected_priority": ticket["priority"],
            "predicted_priority": prediction["priority"],
            "correct": is_correct
        })

        print(
            f'{ticket["id"]}: '
            f'Expected=({ticket["category"]}, {ticket["priority"]}) '
            f'Predicted=({prediction["category"]}, {prediction["priority"]}) '
            f'Correct={is_correct}'
        )

    report = {
        "version": "v1_improved",
        "total": len(tickets),
        "correct": correct,
        "incorrect": len(tickets) - correct,
        "accuracy": round(correct / len(tickets) * 100, 2),
        "details": results
    }

    output_file = RESULTS_DIR / "classification_v1_improved_v4_results.json"

    with open(output_file, "w", encoding="utf-8") as file:
        json.dump(report, file, indent=4)

    print(
        f"\nImproved V1 Accuracy: "
        f"{correct}/{len(tickets)} ({report['accuracy']}%)"
    )
    print(f"Saved to: {output_file}")

    return report



def evaluate_improved_v2():
    """Evaluate improved V2 without overwriting original results."""
    with open(DATA_PATH, "r", encoding="utf-8") as file:
        tickets = json.load(file)

    correct = 0
    results = []

    for ticket in tickets:
        prediction = classify_ticket(ticket["ticket"], "v2_improved")

        category_correct = prediction["category"] == ticket["category"]
        priority_correct = prediction["priority"] == ticket["priority"]
        is_correct = category_correct and priority_correct

        if is_correct:
            correct += 1

        results.append({
            "id": ticket["id"],
            "expected_category": ticket["category"],
            "predicted_category": prediction["category"],
            "expected_priority": ticket["priority"],
            "predicted_priority": prediction["priority"],
            "correct": is_correct
        })

        print(
            f'{ticket["id"]}: '
            f'Expected=({ticket["category"]}, {ticket["priority"]}) '
            f'Predicted=({prediction["category"]}, {prediction["priority"]}) '
            f'Correct={is_correct}'
        )

    report = {
        "version": "v2_improved",
        "total": len(tickets),
        "correct": correct,
        "incorrect": len(tickets) - correct,
        "accuracy": round(correct / len(tickets) * 100, 2),
        "details": results
    }

    output_file = RESULTS_DIR / "classification_v2_improved_results.json"

    with open(output_file, "w", encoding="utf-8") as file:
        json.dump(report, file, indent=4)

    print(
        f"\nImproved V2 Accuracy: "
        f"{correct}/{len(tickets)} ({report['accuracy']}%)"
    )
    print(f"Saved to: {output_file}")

    return report

def evaluate_improved_v3():
    """Evaluate improved V3 without overwriting original results."""
    with open(DATA_PATH, "r", encoding="utf-8") as file:
        tickets = json.load(file)

    correct = 0
    results = []

    for ticket in tickets:
        prediction = classify_ticket(ticket["ticket"], "v3_improved")

        category_correct = prediction["category"] == ticket["category"]
        priority_correct = prediction["priority"] == ticket["priority"]
        is_correct = category_correct and priority_correct

        if is_correct:
            correct += 1

        results.append({
            "id": ticket["id"],
            "expected_category": ticket["category"],
            "predicted_category": prediction["category"],
            "expected_priority": ticket["priority"],
            "predicted_priority": prediction["priority"],
            "correct": is_correct
        })

        print(
            f'{ticket["id"]}: '
            f'Expected=({ticket["category"]}, {ticket["priority"]}) '
            f'Predicted=({prediction["category"]}, {prediction["priority"]}) '
            f'Correct={is_correct}'
        )

    report = {
        "version": "v3_improved",
        "total": len(tickets),
        "correct": correct,
        "incorrect": len(tickets) - correct,
        "accuracy": round(correct / len(tickets) * 100, 2),
        "details": results
    }

    output_file = RESULTS_DIR / "classification_v3_improved_results.json"

    with open(output_file, "w", encoding="utf-8") as file:
        json.dump(report, file, indent=4)

    print(
        f"\nImproved V3 Accuracy: "
        f"{correct}/{len(tickets)} ({report['accuracy']}%)"
    )
    print(f"Saved to: {output_file}")

    return report


if __name__ == "__main__":
    evaluate_all()
