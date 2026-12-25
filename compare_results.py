import json
from pathlib import Path

files = [
    "classification_v1_results.json",
    "classification_v2_results.json",
    "classification_v3_results.json",
    "classification_v1_improved_v4_results.json",
    "classification_v2_improved_results.json",
    "classification_v3_improved_results.json",
]

print("\nFINAL GOLDEN DATASET COMPARISON")
print("-" * 85)
print(
    f"{'Version':<18} | {'Correct':<8} | "
    f"{'Overall':<10} | {'Category':<10} | {'Priority':<10}"
)
print("-" * 85)

for filename in files:
    path = Path("results") / filename

    with open(path, "r", encoding="utf-8") as file:
        data = json.load(file)

    print(
        f"{data['version']:<18} | "
        f"{data['correct']}/{data['total']:<6} | "
        f"{data['accuracy']:<9.2f}% | "
        f"{data['category_accuracy']:<9.2f}% | "
        f"{data['priority_accuracy']:<9.2f}%"
    )

print("-" * 85)