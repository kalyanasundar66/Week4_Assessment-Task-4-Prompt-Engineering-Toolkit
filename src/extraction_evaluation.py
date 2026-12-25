
import json
from pathlib import Path

DATA_FILE = Path("data/resume_paragraphs.json")
RESULTS_FILE = Path("results/extraction_results.json")
SUMMARY_FILE = Path("results/extraction_accuracy_summary.json")


def normalize(value):
    """Normalize text for fair comparisons."""
    return str(value).strip().casefold()


def calculate_skill_metrics(expected_skills, predicted_skills):
    expected = {normalize(skill) for skill in expected_skills}
    predicted = {normalize(skill) for skill in predicted_skills}

    true_positive = len(expected & predicted)

    precision = (
        true_positive / len(predicted) if predicted else 0
    )

    recall = (
        true_positive / len(expected) if expected else 0
    )

    return {
        "true_positive": true_positive,
        "expected_count": len(expected),
        "predicted_count": len(predicted),
        "precision": round(precision * 100, 2),
        "recall": round(recall * 100, 2)
    }


def evaluate_mode(results, expected_by_id):
    evaluated = []

    for result in results:
        if not result["valid"]:
            evaluated.append({
                "resume_id": result["resume_id"],
                "valid": False,
                "name_correct": False,
                "years_experience_correct": False,
                "skill_metrics": {
                    "precision": 0,
                    "recall": 0
                }
            })
            continue

        resume_id = result["resume_id"]
        expected = expected_by_id[resume_id]
        predicted = result["extracted_data"]

        name_correct = (
            normalize(predicted["name"])
            == normalize(expected["name"])
        )

        years_correct = (
            predicted["years_experience"]
            == expected["years_experience"]
        )

        skill_metrics = calculate_skill_metrics(
            expected["skills"],
            predicted["skills"]
        )

        evaluated.append({
            "resume_id": resume_id,
            "valid": True,
            "name_correct": name_correct,
            "years_experience_correct": years_correct,
            "skill_metrics": skill_metrics
        })

    total = len(evaluated)

    valid_count = sum(item["valid"] for item in evaluated)

    name_accuracy = sum(
        item["name_correct"] for item in evaluated
    )

    years_accuracy = sum(
        item["years_experience_correct"] for item in evaluated
    )

    average_precision = sum(
        item["skill_metrics"]["precision"] for item in evaluated
    ) / total if total else 0

    average_recall = sum(
        item["skill_metrics"]["recall"] for item in evaluated
    ) / total if total else 0

    return {
        "total": total,
        "valid": valid_count,
        "invalid": total - valid_count,
        "name_accuracy": round(name_accuracy / total * 100, 2),
        "years_experience_accuracy": round(
            years_accuracy / total * 100, 2
        ),
        "average_skill_precision": round(average_precision, 2),
        "average_skill_recall": round(average_recall, 2),
        "details": evaluated
    }


def main():
    with open(DATA_FILE, "r", encoding="utf-8") as file:
        resumes = json.load(file)

    with open(RESULTS_FILE, "r", encoding="utf-8") as file:
        extraction_report = json.load(file)

    expected_by_id = {
        resume["id"]: resume["expected"]
        for resume in resumes
    }

    without_json = evaluate_mode(
        extraction_report["without_json_mode"]["results"],
        expected_by_id
    )

    with_json = evaluate_mode(
        extraction_report["with_json_mode"]["results"],
        expected_by_id
    )

    summary = {
        "without_json_mode": without_json,
        "with_json_mode": with_json
    }

    with open(SUMMARY_FILE, "w", encoding="utf-8") as file:
        json.dump(summary, file, indent=4)

    print("\nRESUME EXTRACTION ACCURACY")
    
    for mode, report in summary.items():
        print(f"\n{mode.upper()}")
        print(f"Valid outputs: {report['valid']}/{report['total']}")
        print(f"Invalid outputs: {report['invalid']}")
        print(f"Name accuracy: {report['name_accuracy']}%")
        print(
            "Experience accuracy: "
            f"{report['years_experience_accuracy']}%"
        )
        print(
            "Average skill precision: "
            f"{report['average_skill_precision']}%"
        )
        print(
            "Average skill recall: "
            f"{report['average_skill_recall']}%"
        )

    print(f"\nSaved evaluation to: {SUMMARY_FILE}")


if __name__ == "__main__":
    main()
