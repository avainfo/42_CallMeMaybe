"""Independent exact-key and scalar validation after constrained decoding."""

import math

from src.io_utils import check_json_values
from src.models import FunctionDefinition, ParameterValue


def _validate_type(
    parameter_name: str,
    expected_type: str,
    value: ParameterValue,
) -> None:
    """Check exact scalar types, excluding booleans from numeric values."""
    valid = False
    if expected_type == "string":
        valid = isinstance(value, str)
    elif expected_type == "number":
        valid = type(value) in (int, float)
        if isinstance(value, float):
            valid = valid and math.isfinite(value)
    elif expected_type == "integer":
        valid = type(value) is int
    elif expected_type == "boolean":
        valid = type(value) is bool
    elif expected_type == "null":
        valid = value is None
    if not valid:
        raise RuntimeError(
            f"Parameter '{parameter_name}' must be {expected_type}, "
            f"got {type(value).__name__}"
        )
    try:
        check_json_values(value)
    except ValueError as error:
        raise RuntimeError(
            f"Invalid parameter '{parameter_name}': {error}"
        ) from error


def validate_parameters(
    function: FunctionDefinition,
    parameters: dict[str, ParameterValue],
) -> None:
    """Require every declared argument exactly once with the declared type."""
    expected_names = set(function.parameters)
    actual_names = set(parameters)
    missing = sorted(expected_names - actual_names)
    extra = sorted(actual_names - expected_names)
    if missing:
        raise RuntimeError(f"Missing parameter(s): {', '.join(missing)}")
    if extra:
        raise RuntimeError(f"Unexpected parameter(s): {', '.join(extra)}")
    for name, definition in function.parameters.items():
        _validate_type(name, definition.type, parameters[name])


def normalize_parameters(
    function: FunctionDefinition,
    parameters: dict[str, ParameterValue],
) -> dict[str, ParameterValue]:
    """Normalize JSON numbers without losing integer precision."""
    normalized = parameters.copy()

    for name, definition in function.parameters.items():
        if definition.type != "number":
            continue

        value = normalized.get(name)

        if type(value) is not int:
            continue

        try:
            floating = float(value)
        except OverflowError:
            continue

        if math.isfinite(floating) and int(floating) == value:
            normalized[name] = floating

    return normalized
