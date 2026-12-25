
import json
from pathlib import Path

from src.llm_client import generate_response

PROMPTS_FILE = Path("prompts/bad_prompts.json")
RESULTS_FILE = Path("results/prompt_improvement_results.json")


def run_prompt(prompt):
    return generate_response(
        prompt=prompt,
        temperature=0.0
    )


def main():
    with open(PROMPTS_FILE, "r", encoding="utf-8") as file:
        examples = json.load(file)

    results = []

    for example in examples:
        print(f"\nRunning {example['id']}: {example['task']}")

        bad_response = run_prompt(example["bad_prompt"])
        improved_response = run_prompt(example["improved_prompt"])

        result = {
            "id": example["id"],
            "task": example["task"],
            "bad_prompt": example["bad_prompt"],
            "improved_prompt": example["improved_prompt"],
            "bad_response": bad_response,
            "improved_response": improved_response
        }

        results.append(result)

        print("\nBAD PROMPT RESPONSE:")
        print(bad_response)

        print("\nIMPROVED PROMPT RESPONSE:")
        print(improved_response)

    report = {
        "total_examples": len(results),
        "total_api_calls": len(results) * 2,
        "results": results
    }

    RESULTS_FILE.parent.mkdir(exist_ok=True)

    with open(RESULTS_FILE, "w", encoding="utf-8") as file:
        json.dump(report, file, indent=4, ensure_ascii=False)

    print("\nPROMPT IMPROVEMENT EXPERIMENT COMPLETED")
    print(f"Examples tested: {len(results)}")
    print(f"API calls: {len(results) * 2}")
    print(f"Saved to: {RESULTS_FILE}")


if __name__ == "__main__":
    main()
