
import json
from pathlib import Path

from src.config import GEMINI_MODEL
from src.llm_client import generate_response


RESULTS_FILE = Path("results/sampling_results.json")

CREATIVE_PROMPT = """
Write a short, creative 4-line story about a robot
that discovers a garden on Mars.

Make the story imaginative and original.
"""

RUNS_PER_SETTING = 5

MODEL_PARAMETER_SUPPORT = {
    "temperature": False,
    "top_p": False
}


def load_results():
    """Load previous results or create a new report."""

    if RESULTS_FILE.exists():
        with open(RESULTS_FILE, "r", encoding="utf-8") as file:
            report = json.load(file)

        # Start a fresh report if the model or experiment
        # methodology has changed.
        if (
            report.get("model") != GEMINI_MODEL
            or report.get("methodology")
            != "unsupported_sampling_parameters"
        ):
            print("Creating a fresh report for the current methodology.")

            report = None
        else:
            return report

    return {
        "model": GEMINI_MODEL,
        "methodology": "unsupported_sampling_parameters",
        "parameter_support": MODEL_PARAMETER_SUPPORT,
        "limitation": (
            "The configured model does not support temperature "
            "or top_p sampling controls. These experiments record "
            "response variation only. Differences cannot be "
            "attributed to the requested parameter values."
        ),
        "prompt": CREATIVE_PROMPT,
        "temperature_experiment": {
            "runs_per_temperature": RUNS_PER_SETTING,
            "results": []
        },
        "top_p_experiment": {
            "runs_per_setting": RUNS_PER_SETTING,
            "results": []
        }
    }


def save_results(report):
    """Save the experiment report."""

    RESULTS_FILE.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with open(RESULTS_FILE, "w", encoding="utf-8") as file:
        json.dump(
            report,
            file,
            indent=4,
            ensure_ascii=False
        )


def run_experiment(
    report,
    experiment,
    temperature,
    top_p
):
    """Run repeated creative generations without unsupported settings."""

    results = report[experiment]["results"]

    for run_number in range(1, RUNS_PER_SETTING + 1):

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
            f"\nTemperature label={temperature}, "
            f"top_p label={top_p}, Run={run_number}"
        )

        # Do not send unsupported temperature or top_p values.
        response = generate_response(
            prompt=CREATIVE_PROMPT
        )

        results.append({
            "temperature": temperature,
            "top_p": top_p,
            "run": run_number,
            "parameters_applied": False,
            "response": response
        })

        save_results(report)

        print(response[:150])


def run_sampling_experiments():
    """Run the repeated creative response experiment."""

    report = load_results()

    print(f"Model: {GEMINI_MODEL}")
    print("Temperature support: Not supported")
    print("Top-p support: Not supported")
    print("These are response-variation observations only.")

    # Temperature-labelled groups.
    for temperature in [0.0, 0.7, 1.2]:
        run_experiment(
            report,
            "temperature_experiment",
            temperature,
            0.95
        )

    # Top-p-labelled groups.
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
    print(f"Temperature-labelled responses: {temperature_count}/15")
    print(f"Top-p-labelled responses: {top_p_count}/10")
    print(f"Total responses: {temperature_count + top_p_count}/25")
    print(f"Model: {report['model']}")
    print(f"Saved to: {RESULTS_FILE}")

    print("\nIMPORTANT LIMITATION:")
    print(report["limitation"])


if __name__ == "__main__":
    run_sampling_experiments()
