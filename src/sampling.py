
import json
from pathlib import Path

from src.config import (
    LLM_PROVIDER,
    OLLAMA_MODEL,
    GEMINI_MODEL,
)
from src.llm_client import generate_response


RESULTS_FILE = Path("results/sampling_ollama_results.json")

CREATIVE_PROMPT = """
Write a short, creative 4-line story about a robot
that discovers a garden on Mars.

Make the story imaginative and original.
"""

RUNS_PER_SETTING = 5

TEMPERATURE_VALUES = [0.0, 0.7, 1.2]
TOP_P_VALUES = [0.3, 0.95]

# Sampling controls are genuinely applied by the Ollama provider.
PARAMETERS_SUPPORTED = LLM_PROVIDER == "ollama"

MODEL_NAME = (
    OLLAMA_MODEL if LLM_PROVIDER == "ollama"
    else GEMINI_MODEL
)


def load_results():
    """Load matching experiment results or create a fresh report."""

    if RESULTS_FILE.exists():
        with open(RESULTS_FILE, "r", encoding="utf-8") as file:
            report = json.load(file)

        if (
            report.get("model") == MODEL_NAME
            and report.get("provider") == LLM_PROVIDER
            and report.get("methodology") == "actual_sampling_parameters"
        ):
            return report

        print("Creating a fresh report for the current experiment.")

    return {
        "provider": LLM_PROVIDER,
        "model": MODEL_NAME,
        "methodology": "actual_sampling_parameters",
        "parameter_support": {
            "temperature": PARAMETERS_SUPPORTED,
            "top_p": PARAMETERS_SUPPORTED,
        },
        "parameters_applied": PARAMETERS_SUPPORTED,
        "prompt": CREATIVE_PROMPT,
        "temperature_experiment": {
            "runs_per_temperature": RUNS_PER_SETTING,
            "results": [],
        },
        "top_p_experiment": {
            "runs_per_setting": RUNS_PER_SETTING,
            "results": [],
        },
    }


def save_results(report):
    """Save experiment results as JSON."""

    RESULTS_FILE.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with open(RESULTS_FILE, "w", encoding="utf-8") as file:
        json.dump(
            report,
            file,
            indent=4,
            ensure_ascii=False,
        )


def run_experiment(
    report,
    experiment,
    temperature,
    top_p,
):
    """Run five generations with the requested sampling settings."""

    if not PARAMETERS_SUPPORTED:
        raise RuntimeError(
            "Actual sampling experiments require Ollama. "
            "Set LLM_PROVIDER=ollama in your .env file."
        )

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
            f"\nTemperature={temperature}, "
            f"Top-p={top_p}, Run={run_number}"
        )

        response = generate_response(
            prompt=CREATIVE_PROMPT,
            temperature=temperature,
            top_p=top_p,
        )

        results.append({
            "temperature": temperature,
            "top_p": top_p,
            "run": run_number,
            "parameters_applied": True,
            "response": response,
        })

        save_results(report)

        print("Response:", response[:200])


def run_sampling_experiments():
    """Run temperature and top-p experiments."""

    if LLM_PROVIDER != "ollama":
        raise RuntimeError(
            "Select Ollama in .env before running this experiment."
        )

    report = load_results()

    print("=" * 55)
    print("SAMPLING EXPERIMENT")
    print("=" * 55)
    print(f"Provider: {LLM_PROVIDER}")
    print(f"Model: {MODEL_NAME}")
    print(f"Temperature values: {TEMPERATURE_VALUES}")
    print(f"Top-p values: {TOP_P_VALUES}")
    print(f"Runs per setting: {RUNS_PER_SETTING}")
    print("Actual sampling parameters: Enabled")

    # Experiment 1: Vary temperature while keeping top-p fixed.
    for temperature in TEMPERATURE_VALUES:
        run_experiment(
            report,
            "temperature_experiment",
            temperature,
            0.95,
        )

    # Experiment 2: Vary top-p while keeping temperature fixed.
    for top_p in TOP_P_VALUES:
        run_experiment(
            report,
            "top_p_experiment",
            0.7,
            top_p,
        )

    temperature_count = len(
        report["temperature_experiment"]["results"]
    )

    top_p_count = len(
        report["top_p_experiment"]["results"]
    )

    print("\n" + "=" * 55)
    print("SAMPLING EXPERIMENT SUMMARY")
    print("=" * 55)
    print(f"Temperature responses: {temperature_count}/15")
    print(f"Top-p responses: {top_p_count}/10")
    print(f"Total responses: {temperature_count + top_p_count}/25")
    print(f"Provider: {LLM_PROVIDER}")
    print(f"Model: {MODEL_NAME}")
    print("Parameters applied: Yes")
    print(f"Results saved to: {RESULTS_FILE}")


if __name__ == "__main__":
    run_sampling_experiments()
