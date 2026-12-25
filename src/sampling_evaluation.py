
import json
import re
from pathlib import Path
from collections import Counter


RESULTS_FILE = Path("results/sampling_ollama_results.json")
REPORT_FILE = Path("results/sampling_diversity_report.json")


def calculate_metrics(responses):
    """Calculate objective text-diversity metrics."""

    if not responses:
        return {
            "total_responses": 0,
            "unique_responses": 0,
            "unique_response_ratio": 0.0,
            "average_word_count": 0.0,
            "vocabulary_diversity": 0.0,
        }

    normalized = [
        re.sub(r"\s+", " ", text.strip().lower())
        for text in responses
    ]

    unique_count = len(set(normalized))

    all_words = []

    for response in responses:
        words = re.findall(r"\b[a-zA-Z0-9']+\b", response.lower())
        all_words.extend(words)

    total_words = len(all_words)
    unique_words = len(set(all_words))

    return {
        "total_responses": len(responses),
        "unique_responses": unique_count,
        "unique_response_ratio": round(
            unique_count / len(responses) * 100, 2
        ),
        "average_word_count": round(
            total_words / len(responses), 2
        ),
        "vocabulary_diversity": round(
            unique_words / total_words, 4
        ) if total_words else 0.0,
    }


def evaluate_experiment(results, group_key):
    """Evaluate diversity separately for each sampling setting."""

    grouped = {}

    for item in results:
        setting = item[group_key]
        grouped.setdefault(setting, []).append(item["response"])

    report = {}

    for setting, responses in sorted(grouped.items()):
        metrics = calculate_metrics(responses)
        report[str(setting)] = metrics

    return report


def run_evaluation():
    """Generate the sampling diversity report."""

    if not RESULTS_FILE.exists():
        raise FileNotFoundError(
            f"Sampling results not found: {RESULTS_FILE}"
        )

    with open(RESULTS_FILE, "r", encoding="utf-8") as file:
        data = json.load(file)

    if not data.get("parameters_applied", False):
        raise ValueError(
            "Sampling parameters were not confirmed as applied."
        )

    temperature_results = data["temperature_experiment"]["results"]
    top_p_results = data["top_p_experiment"]["results"]

    report = {
        "provider": data["provider"],
        "model": data["model"],
        "methodology": data["methodology"],
        "temperature_analysis": evaluate_experiment(
            temperature_results,
            "temperature",
        ),
        "top_p_analysis": evaluate_experiment(
            top_p_results,
            "top_p",
        ),
        "metric_definitions": {
            "unique_response_ratio": (
                "Percentage of distinct normalized responses."
            ),
            "average_word_count": (
                "Average number of words per generated response."
            ),
            "vocabulary_diversity": (
                "Unique words divided by total words."
            ),
        },
    }

    REPORT_FILE.parent.mkdir(parents=True, exist_ok=True)

    with open(REPORT_FILE, "w", encoding="utf-8") as file:
        json.dump(report, file, indent=4, ensure_ascii=False)

    print("\nTEMPERATURE DIVERSITY ANALYSIS")

    for setting, metrics in report["temperature_analysis"].items():
        print(f"\nTemperature: {setting}")
        for name, value in metrics.items():
            print(f"{name}: {value}")

    print("\nTOP-P DIVERSITY ANALYSIS")

    for setting, metrics in report["top_p_analysis"].items():
        print(f"\nTop-p: {setting}")
        for name, value in metrics.items():
            print(f"{name}: {value}")

    print(f"\nReport saved to: {REPORT_FILE}")


if __name__ == "__main__":
    run_evaluation()
