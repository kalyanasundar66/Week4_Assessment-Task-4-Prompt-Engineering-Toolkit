import json
from pathlib import Path

files = [
    "classification_v1_improved_v4_results.json",
    "classification_v2_improved_results.json",
    "classification_v3_improved_results.json"
]

for filename in files:
    path = Path("results") / filename

    with open(path, "r", encoding="utf-8") as file:
        data = json.load(file)

    print(
        data["version"],
        ":",
        data["correct"],
        "/",
        data["total"],
        "=",
        data["accuracy"],
        "%"
    )