import json
from pathlib import Path


def check_file(path: str) -> bool:
    checker = Path(path)
    return checker.exists()


def create_file(path: str) -> None:
    maker = Path(path)
    maker.parent.mkdir(parents=True, exist_ok=True)

    if not maker.exists():
        with maker.open("w", encoding="utf-8") as file:
            json.dump([], file, indent=2)


def write_json_file(path: str, data: object) -> None:
    file_path = Path(path)
    file_path.parent.mkdir(parents=True, exist_ok=True)

    with file_path.open("w", encoding="utf-8") as file:
        json.dump(data, file, indent=2)
