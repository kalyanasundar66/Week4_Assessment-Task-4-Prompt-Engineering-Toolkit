import json
from pathlib import Path


ROOT_DIR = Path(__file__).resolve().parent
RESULTS_DIR = ROOT_DIR / "results"


def display_result(filename, title):
    """Display a saved experiment result."""
    file_path = RESULTS_DIR / filename

    print(f"\n{'=' * 60}")
    print(title)
    print("=" * 60)

    if not file_path.exists():
        print(f"Result file not found: {file_path}")
        return

    try:
        with open(file_path, "r", encoding="utf-8") as file:
            data = json.load(file)

        print(json.dumps(data, indent=2, ensure_ascii=False))

    except json.JSONDecodeError:
        print("Error: Result file contains invalid JSON.")


def main():
    print("=" * 60)
    print("       PROMPT ENGINEERING TOOLKIT")
    print("=" * 60)

    experiments = [
        ("classification_summary.json", "1. BASELINE CLASSIFICATION RESULTS"),
        ("classification_v1_improved_v4_results.json",
         "2. FINAL IMPROVED CLASSIFICATION V1"),
        ("classification_v2_improved_results.json",
         "3. IMPROVED CLASSIFICATION V2"),
        ("classification_v3_improved_results.json",
         "4. IMPROVED CLASSIFICATION V3"),
        ("reasoning_results.json", "5. REASONING COMPARISON"),
        ("sampling_results.json", "6. SAMPLING EXPERIMENT"),
        ("extraction_results.json", "7. STRUCTURED EXTRACTION"),
        ("extraction_accuracy_summary.json",
         "8. EXTRACTION ACCURACY EVALUATION"),
        ("prompt_improvement_results.json",
         "9. BAD PROMPT IMPROVEMENT"),
    ]

    for filename, title in experiments:
        display_result(filename, title)

    print("\n" + "=" * 60)
    print("PROMPT ENGINEERING TOOLKIT EXECUTION COMPLETED")
    print("=" * 60)


if __name__ == "__main__":
    main()