
import json
from pathlib import Path
from typing import Any


def load_json_file(file_path: str | Path) -> Any:
    """Read and return data from a JSON file."""
    path = Path(file_path)

    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")

    with open(path, "r", encoding="utf-8") as file:
        return json.load(file)


def save_json_file(data: Any, file_path: str | Path) -> None:
    """Save Python data as formatted JSON."""
    path = Path(file_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    with open(path, "w", encoding="utf-8") as file:
        json.dump(data, file, indent=2, ensure_ascii=False)


def ensure_directory(directory: str | Path) -> Path:
    """Create a directory if it does not exist."""
    path = Path(directory)
    path.mkdir(parents=True, exist_ok=True)
    return path


def normalize_text(value: str) -> str:
    """Normalize text by removing extra whitespace and lowercasing."""
    return " ".join(value.strip().lower().split())
