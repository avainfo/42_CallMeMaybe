"""Hostile input, atomic output, CLI and schema-boundary regression tests."""

import json
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from src import cli
from src.io_utils import read_json, strict_loads, write_json
from src.models import FunctionDefinitions


@pytest.mark.parametrize(
    "text",
    [
        "NaN",
        "Infinity",
        "-Infinity",
        "1e999",
        '"\\ud800"',
        '{"a": 1, "a": 2}',
        "9" * 5000,
        "[" * 2000,
    ],
)
def test_hostile_json_is_rejected(text: str, tmp_path: Path) -> None:
    """Turn invalid constants, Unicode, duplicate keys and resource
    abuse into errors."""
    path = tmp_path / "hostile.json"
    path.write_text(text)
    with pytest.raises(RuntimeError, match="Invalid JSON"):
        read_json(path)


@pytest.mark.parametrize("payload", [b"\xff", b"\xc3", b"\x80"])
def test_non_utf8_file_is_rejected(payload: bytes, tmp_path: Path) -> None:
    """Reject malformed UTF-8 rather than replacing or losing bytes."""
    path = tmp_path / "input.json"
    path.write_bytes(payload)
    with pytest.raises(RuntimeError):
        read_json(path)


@pytest.mark.parametrize(
    "data",
    [float("nan"), float("inf"), float("-inf"), "\ud800", 10**5000],
    ids=["nan", "inf", "negative-inf", "surrogate", "huge"],
)
def test_failed_output_keeps_previous_file(data: Any, tmp_path: Path) -> None:
    """An invalid result cannot truncate a previous successfully
    written file."""
    path = tmp_path / "results.json"
    path.write_text("previous output")
    with pytest.raises(RuntimeError, match="Unable to write"):
        write_json(path, data)
    assert path.read_text() == "previous output"
    assert list(tmp_path.iterdir()) == [path]


def test_write_round_trip_unicode_and_finite_numbers(tmp_path: Path) -> None:
    """Produce strict parseable Unicode JSON without losing argument types."""
    path = tmp_path / "new" / "output.json"
    data = {"text": '😀 say "hi"\n', "number": -1.2e-5, "flag": False}
    write_json(path, data)
    assert strict_loads(path.read_text()) == data


@pytest.mark.parametrize(
    "error",
    [
        UnicodeDecodeError("utf-8", b"\xff", 0, 1, "bad input"),
        UnicodeEncodeError("utf-8", "\ud800", 0, 1, "bad output"),
        ValueError("huge integer"),
        OSError("model unavailable"),
        ImportError("SDK missing"),
        MemoryError("model allocation failed"),
        RuntimeError("inference failed"),
    ],
)
def test_cli_error_boundary(
    error: Exception,
    monkeypatch: Any,
    capsys: Any,
) -> None:
    """Every catchable pipeline failure gets Error and status 1, no
    traceback."""

    def fail() -> int:
        """Simulate a failure at any pipeline boundary."""
        raise error

    monkeypatch.setattr(cli, "run", fail)
    with pytest.raises(SystemExit) as exit_info:
        cli.main()
    assert exit_info.value.code == 1
    captured = capsys.readouterr()
    assert captured.err.startswith("Error: ")
    assert "Traceback" not in captured.err


def test_empty_batch_does_not_load_model(tmp_path: Path) -> None:
    """An empty input is a valid empty output, without an inference
    dependency."""
    inputs = tmp_path / "input.json"
    output = tmp_path / "output.json"
    inputs.write_text("[]")

    def forbidden() -> None:
        """Fail the test if model initialization is attempted."""
        raise AssertionError("Model should not load")

    assert (
        cli.run(
            ["--input", str(inputs), "--output", str(output)],
            client_factory=forbidden,
        )
        == 0
    )
    assert json.loads(output.read_text()) == []


def test_catalogue_validation() -> None:
    """Reject empty catalogues, duplicate names and unsupported
    scalar types."""
    definition = {
        "name": "arbitrary",
        "description": "Description",
        "parameters": {},
        "returns": {"type": "string"},
    }
    with pytest.raises(ValidationError, match="between 1 and 128"):
        FunctionDefinitions.model_validate([])
    with pytest.raises(ValidationError, match="unique"):
        FunctionDefinitions.model_validate([definition, definition])
    definition["parameters"] = {"x": {"type": "unknown"}}
    with pytest.raises(ValidationError):
        FunctionDefinitions.model_validate([definition])


def test_io_failure_preserves_destination(
    tmp_path: Path,
    monkeypatch: Any,
) -> None:
    """Clean the temporary file when an atomic replace fails."""
    path = tmp_path / "output.json"
    path.write_text("old")

    def fail_replace(self: Path, target: Path) -> None:
        """Simulate a filesystem error after writing the temporary file."""
        raise OSError("replace failed")

    monkeypatch.setattr(Path, "replace", fail_replace)
    with pytest.raises(RuntimeError):
        write_json(path, {"valid": True})
    assert path.read_text() == "old"
    assert list(tmp_path.iterdir()) == [path]


def test_v17_default_output_path() -> None:
    """Use the exact default output path required by subject v1.7."""
    args = cli.build_parser().parse_args([])

    assert args.output == Path("data/output/function_calls.json")
