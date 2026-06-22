"""File loading and writing helpers for CallMeMaybe."""

import json
from json import JSONDecodeError
from pathlib import Path

from pydantic import ValidationError

from src.utils.models import (
    FunctionCallResult,
    FunctionDefinition,
    InputPrompt,
)


def read_json_file(path: Path) -> object:
    """Read and decode a JSON file.

    Args:
        path: Path to the JSON file.

    Returns:
        The decoded JSON content.

    Raises:
        RuntimeError: If the file is missing, unreadable, or invalid.
    """
    try:
        with path.open("r", encoding="utf-8") as file:
            return json.load(file)
    except FileNotFoundError as error:
        raise RuntimeError(f"Input file not found: {path}") from error
    except PermissionError as error:
        message = f"Permission denied while reading: {path}"
        raise RuntimeError(message) from error
    except JSONDecodeError as error:
        message = f"Invalid JSON in {path}: {error.msg} at line {error.lineno}"
        raise RuntimeError(message) from error
    except OSError as error:
        raise RuntimeError(f"Unable to read {path}: {error}") from error


def load_functions_definition(path: Path) -> list[FunctionDefinition]:
    """Load and validate the function definition file.

    Args:
        path: Path to functions_definition.json.

    Returns:
        A validated list of function definitions.

    Raises:
        RuntimeError: If the JSON shape or model validation is invalid.
    """
    raw_data = read_json_file(path)
    if not isinstance(raw_data, list):
        message = "Function definitions file must contain a JSON array"
        raise RuntimeError(message)

    try:
        return [FunctionDefinition.model_validate(item) for item in raw_data]
    except ValidationError as error:
        message = f"Invalid function definition schema: {error}"
        raise RuntimeError(message) from error


def load_input_prompts(path: Path) -> list[InputPrompt]:
    """Load and validate the input prompts file.

    Args:
        path: Path to function_calling_tests.json.

    Returns:
        A validated list of input prompts.

    Raises:
        RuntimeError: If the JSON shape or model validation is invalid.
    """
    raw_data = read_json_file(path)
    if not isinstance(raw_data, list):
        raise RuntimeError("Input prompts file must contain a JSON array")

    try:
        return [InputPrompt.model_validate(item) for item in raw_data]
    except ValidationError as error:
        raise RuntimeError(f"Invalid input prompt schema: {error}") from error


def write_results(path: Path, results: list[FunctionCallResult]) -> None:
    """Write function call results as a valid JSON array.

    Args:
        path: Destination path for the output JSON file.
        results: Validated results to write.

    Raises:
        RuntimeError: If the file cannot be written.
    """
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        data = [result.model_dump(mode="json") for result in results]
        with path.open("w", encoding="utf-8") as file:
            json.dump(data, file, indent=2)
            file.write("\n")
    except OSError as error:
        message = f"Unable to write output file {path}: {error}"
        raise RuntimeError(message) from error
