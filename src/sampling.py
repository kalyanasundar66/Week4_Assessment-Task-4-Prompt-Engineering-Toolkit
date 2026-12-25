
import json
from pathlib import Path

from src.llm_client import generate_response

RESULTS_FILE = Path("results/sampling_results.json")

CREATIVE_PROMPT = """
Write a short, creative 4-line story about a robot
that discovers a garden on Mars.

Make the story imaginative and original.
"""


def load_results():
    if RESULTS_FILE.exists():
        with open(RESULTS_FILE, "r", encoding="utf-8") as file:
            return json.load(file)

    return {
        "prompt": CREATIVE_PROMPT,
        "temperature_experiment": {
            "runs_per_temperature": 5,
            "results": []
        },
        "top_p_experiment": {
            "runs_per_setting": 5,
            "results": []
        }
    }


def save_results(report):
    RESULTS_FILE.parent.mkdir(exist_ok=True)

    with open(RESULTS_FILE, "w", encoding="utf-8") as file:
        json.dump(report, file, indent=4, ensure_ascii=False)


def run_experiment(report, experiment, temperature, top_p):
    results = report[experiment]["results"]

    for run_number in range(1, 6):

        already_completed = any(
            item["temperature"] == temperature
            and item["top_p"] == top_p
            and item["run"] == run_number
            for item in results
        )

        if already_completed:
            print(f"Skipping completed run {run_number}")
            continue

        print(
            f"\nTemperature={temperature}, "
            f"top_p={top_p}, Run={run_number}"
        )

        response = generate_response(
            prompt=CREATIVE_PROMPT,
            temperature=temperature,
            top_p=top_p
        )

        results.append({
            "temperature": temperature,
            "top_p": top_p,
            "run": run_number,
            "response": response
        })

        save_results(report)
        print(response[:150])


def run_sampling_experiments():
    report = load_results()

    # Temperature comparison: five runs per temperature.
    for temperature in [0.0, 0.7, 1.2]:
        run_experiment(
            report,
            "temperature_experiment",
            temperature,
            0.95
        )

    # Top-p comparison: five runs per setting.
    for top_p in [0.3, 0.95]:
        run_experiment(
            report,
            "top_p_experiment",
            0.7,
            top_p
        )

    temperature_count = len(
        report["temperature_experiment"]["results"]
    )
    top_p_count = len(
        report["top_p_experiment"]["results"]
    )

    print("\nSAMPLING EXPERIMENT STATUS")
    print(f"Temperature responses: {temperature_count}/15")
    print(f"Top-p responses: {top_p_count}/10")
    print(f"Total responses: {temperature_count + top_p_count}/25")
    print(f"Saved to: {RESULTS_FILE}")


if __name__ == "__main__":
    run_sampling_experiments()
