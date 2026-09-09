"""Tests for JSON loading and validation helpers."""

import json
from pathlib import Path

import pytest

from src.io_utils import load_function_definitions, read_json


def test_read_json_valid_file(tmp_path: Path) -> None:
    path = tmp_path / "valid.json"
    expected = {"name": "CallMeMaybe", "count": 42}
    path.write_text(json.dumps(expected), encoding="utf-8")

    assert read_json(path) == expected


def test_read_json_missing_file(tmp_path: Path) -> None:
    path = tmp_path / "missing.json"

    with pytest.raises(RuntimeError, match="File not found"):
        read_json(path)


def test_read_json_invalid_json(tmp_path: Path) -> None:
    path = tmp_path / "invalid.json"
    path.write_text("{invalid", encoding="utf-8")

    with pytest.raises(RuntimeError, match="Invalid JSON"):
        read_json(path)


def test_load_function_definitions_validates_entries(tmp_path: Path) -> None:
    path = tmp_path / "functions.json"
    path.write_text(
        json.dumps(
            [
                {
                    "name": "fn_add_numbers",
                    "description": "Add two numbers.",
                    "parameters": {
                        "a": {"type": "number"},
                        "b": {"type": "number"},
                    },
                    "returns": {"type": "number"},
                }
            ]
        ),
        encoding="utf-8",
    )

    functions = load_function_definitions(path)

    assert len(functions) == 1
    assert functions[0].name == "fn_add_numbers"
    assert functions[0].parameters["a"].type == "number"


def test_load_function_definitions_rejects_invalid_entry(
    tmp_path: Path,
) -> None:
    path = tmp_path / "functions.json"
    path.write_text(
        json.dumps(
            [
                {
                    "name": "fn_bad",
                    "description": "Missing returns.",
                    "parameters": {},
                }
            ]
        ),
        encoding="utf-8",
    )

    with pytest.raises(RuntimeError, match="Invalid function definitions"):
        load_function_definitions(path)
