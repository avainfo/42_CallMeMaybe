"""Strict JSON reading and atomic UTF-8 writing with bounded resources."""

import json
import math
import os
import tempfile
from decimal import Decimal
from pathlib import Path
from typing import TypeVar

from pydantic import RootModel, ValidationError

from src.models import FunctionDefinition, FunctionDefinitions, InputPrompt
from src.models import InputPrompts

ModelItem = TypeVar("ModelItem")
MAX_FILE_BYTES = 8 * 1024 * 1024
MAX_NUMBER_CHARS = 128


def schema_string(value: str) -> str:
    """Encode a schema string without exposing tokenizer control markers."""
    return json.dumps(value, ensure_ascii=True).replace("<", "\\u003c")


def reject_constant(value: str) -> None:
    """Reject JavaScript constants which are not JSON numbers."""
    raise ValueError(f"Non-JSON numeric constant: {value}")


def parse_number(value: str) -> int | float:
    """Convert a bounded JSON number and reject floating-point overflow."""
    if len(value) > MAX_NUMBER_CHARS:
        raise ValueError("Number exceeds 128 characters")
    if any(char in value for char in ".eE"):
        number = float(value)
        if not math.isfinite(number):
            raise ValueError("Number is outside the finite float range")
        if number == 0.0 and Decimal(value) != 0:
            raise ValueError("Number is below the nonzero float range")
        return number
    return int(value)


def unique_object(pairs: list[tuple[str, object]]) -> dict[str, object]:
    """Reject duplicate keys instead of silently keeping the last value."""
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate JSON key: {key!r}")
        result[key] = value
    return result


def check_json_values(value: object) -> None:
    """Reject nonfinite numbers and lone Unicode surrogates recursively."""
    if isinstance(value, str):
        value.encode("utf-8", errors="strict")
    elif isinstance(value, float) and not math.isfinite(value):
        raise ValueError("Nonfinite number is not permitted in JSON")
    elif isinstance(value, dict):
        for key, item in value.items():
            if not isinstance(key, str):
                raise ValueError("JSON object keys must be strings")
            check_json_values(key)
            check_json_values(item)
    elif isinstance(value, list):
        for item in value:
            check_json_values(item)


def strict_loads(text: str) -> object:
    """Parse strict JSON, rejecting duplicates, nonfinite values and
    Unicode."""
    result: object = json.loads(
        text, parse_constant=reject_constant, parse_int=parse_number,
        parse_float=parse_number, object_pairs_hook=unique_object,
    )
    check_json_values(result)
    return result


def read_json(path: Path, max_bytes: int = MAX_FILE_BYTES) -> object:
    """Read at most eight MiB of strict UTF-8 JSON with contextual errors."""
    try:
        with path.open("rb") as source:
            data = source.read(max_bytes + 1)
        if len(data) > max_bytes:
            raise ValueError(f"Input file exceeds {max_bytes} bytes")
        return strict_loads(data.decode("utf-8", errors="strict"))
    except FileNotFoundError as error:
        raise RuntimeError(f"File not found: {path}") from error
    except (OSError, ValueError, RecursionError) as error:
        message = f"Invalid JSON or unreadable file {path}: {error}"
        raise RuntimeError(message) from error


def validate_json_list(
    path: Path,
    model: type[RootModel[list[ModelItem]]],
    label: str,
) -> list[ModelItem]:
    """Load and validate a JSON list, reporting the first schema error."""
    raw_data = read_json(path)
    try:
        return model.model_validate(raw_data).root
    except ValidationError as error:
        first = error.errors(include_url=False, include_input=False)[0]
        location = ".".join(str(part) for part in first["loc"])
        raise RuntimeError(
            f"Invalid {label} in {path} at {location}: {first['msg']}"
        ) from error


def load_function_definitions(path: Path) -> list[FunctionDefinition]:
    """Load the catalogue before any model initialization."""
    return validate_json_list(
        path, FunctionDefinitions, "function definitions",
    )


def load_input_prompts(path: Path) -> list[InputPrompt]:
    """Load validated requests from a JSON array."""
    return validate_json_list(path, InputPrompts, "input prompts")


def write_json(path: Path, data: object) -> None:
    """Serialize strictly, then atomically replace the destination
    on success."""
    temporary: Path | None = None
    try:
        check_json_values(data)
        text = json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False)
        payload = (text + "\n").encode("utf-8", errors="strict")
        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(
            mode="wb", dir=path.parent, prefix=f".{path.name}.", delete=False,
        ) as destination:
            temporary = Path(destination.name)
            destination.write(payload)
            destination.flush()
            os.fsync(destination.fileno())
        temporary.replace(path)
    except (OSError, ValueError, TypeError, RecursionError) as error:
        raise RuntimeError(f"Unable to write {path}: {error}") from error
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
