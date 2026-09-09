"""JSON file loading and Pydantic validation helpers."""

import json
from json import JSONDecodeError
from pathlib import Path
from typing import TypeVar

from pydantic import RootModel, ValidationError

from src.models import FunctionDefinition, FunctionDefinitions, InputPrompt
from src.models import InputPrompts

ModelItem = TypeVar("ModelItem")


def read_json(path: Path) -> object:
    """Read and decode a JSON file using UTF-8.

    Args:
        path: File to read.

    Returns:
        The decoded JSON value.

    Raises:
        RuntimeError: If the file is missing, unreadable, or malformed.
    """
    try:
        with path.open("r", encoding="utf-8") as input_file:
            return json.load(input_file)
    except FileNotFoundError as error:
        raise RuntimeError(f"File not found: {path}") from error
    except PermissionError as error:
        message = f"Permission denied while reading: {path}"
        raise RuntimeError(message) from error
    except JSONDecodeError as error:
        message = (
            f"Invalid JSON in {path} at line {error.lineno}, "
            f"column {error.colno}: {error.msg}"
        )
        raise RuntimeError(message) from error
    except OSError as error:
        raise RuntimeError(f"Unable to read {path}: {error}") from error


def validate_json_list(
    path: Path,
    model: type[RootModel[list[ModelItem]]],
    label: str,
) -> list[ModelItem]:
    """Read a JSON file and validate its top-level array and entries.

    Args:
        path: JSON file to read.
        model: Pydantic root model describing the expected array.
        label: Human-readable input kind used in error messages.

    Returns:
        A list of validated model instances.

    Raises:
        RuntimeError: If the decoded data does not match the model.
    """
    raw_data = read_json(path)
    try:
        return model.model_validate(raw_data).root
    except ValidationError as error:
        details = error.errors(include_url=False)
        first_error = details[0]
        location = ".".join(str(part) for part in first_error["loc"])
        location_text = f" at {location}" if location else ""
        message = first_error["msg"]
        raise RuntimeError(
            f"Invalid {label} in {path}{location_text}: {message}"
        ) from error


def load_function_definitions(path: Path) -> list[FunctionDefinition]:
    """Load validated function definitions from a JSON file.

    Args:
        path: Function-definition file.

    Returns:
        Validated function definitions.
    """
    return validate_json_list(
        path,
        FunctionDefinitions,
        "function definitions",
    )


def load_input_prompts(path: Path) -> list[InputPrompt]:
    """Load validated input prompts from a JSON file.

    Args:
        path: Prompt input file.

    Returns:
        Validated input prompts.
    """
    return validate_json_list(path, InputPrompts, "input prompts")


def write_json(path: Path, data: object) -> None:
    """Write JSON data using the project output formatting.

    Args:
        path: Output file path.
        data: JSON-serializable value to write.

    Raises:
        RuntimeError: If the file cannot be written.
    """
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as output_file:
            json.dump(data, output_file, indent=2, ensure_ascii=False)
            output_file.write("\n")
    except OSError as error:
        raise RuntimeError(f"Unable to write {path}: {error}") from error
