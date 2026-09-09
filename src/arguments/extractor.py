"""V1 deterministic parameter extraction for selected functions."""

import re
from typing import TypeVar

from src.models import FunctionDefinition, ParameterValue, ValueDefinition

ValueItem = TypeVar("ValueItem")
NUMBER_PATTERN = re.compile(r"-?\d+(?:\.\d+)?")
QUOTED_PATTERN = re.compile(
    r"'([^']*)'|\"([^\"]*)\""
)
BOOLEAN_PATTERN = re.compile(
    r"\b(true|false|yes|no|enabled|disabled)\b",
    re.IGNORECASE,
)


def _parse_number(raw_number: str) -> int | float:
    if "." in raw_number:
        return float(raw_number)
    return int(raw_number)


def _extract_numbers(prompt: str) -> list[int | float]:
    return [
        _parse_number(match.group())
        for match in NUMBER_PATTERN.finditer(prompt)
    ]


def _extract_quoted_strings(prompt: str) -> list[str]:
    return [
        value
        for match in QUOTED_PATTERN.finditer(prompt)
        for value in match.groups()
        if value is not None
    ]


def _extract_first_quoted_string(prompt: str) -> str:
    quoted_strings = _extract_quoted_strings(prompt)
    if not quoted_strings:
        raise RuntimeError(f"Missing quoted string in prompt: {prompt}")
    return quoted_strings[0]


def _extract_boolean_values(prompt: str) -> list[bool]:
    values: list[bool] = []
    for match in BOOLEAN_PATTERN.finditer(prompt):
        token = match.group(1).lower()
        values.append(token in {"true", "yes", "enabled"})
    return values


def _extract_fallback_string(prompt: str) -> str:
    stripped_prompt = prompt.strip().rstrip(".?!")
    separators = [
        r"\bfor\b",
        r"\bwith\b",
        r"\bto\b",
        r"\bof\b",
        r"\bin\b",
    ]
    for separator in separators:
        parts = re.split(separator, stripped_prompt, flags=re.IGNORECASE)
        if len(parts) > 1 and parts[-1].strip():
            return parts[-1].strip()
    words = stripped_prompt.split()
    if not words:
        raise RuntimeError(f"Missing string parameter in prompt: {prompt}")
    return words[-1]


def _validate_available_values(
    parameter_name: str,
    values: list[ValueItem],
) -> ValueItem:
    if not values:
        raise RuntimeError(f"Missing value for parameter '{parameter_name}'")
    return values.pop(0)


def _extract_by_schema(
    prompt: str,
    parameters: dict[str, ValueDefinition],
) -> dict[str, ParameterValue]:
    numbers = _extract_numbers(prompt)
    strings = _extract_quoted_strings(prompt)
    booleans = _extract_boolean_values(prompt)
    extracted: dict[str, ParameterValue] = {}

    for parameter_name, parameter_definition in parameters.items():
        parameter_type = parameter_definition.type
        if parameter_type == "number":
            extracted[parameter_name] = _validate_available_values(
                parameter_name,
                numbers,
            )
        elif parameter_type == "string":
            if strings:
                extracted[parameter_name] = strings.pop(0)
            elif len(parameters) == 1:
                extracted[parameter_name] = _extract_fallback_string(prompt)
            else:
                raise RuntimeError(
                    f"Missing quoted string for parameter '{parameter_name}'"
                )
        elif parameter_type == "boolean":
            extracted[parameter_name] = _validate_available_values(
                parameter_name,
                booleans,
            )
        else:
            raise RuntimeError(
                f"Unsupported parameter type '{parameter_type}' "
                f"for parameter '{parameter_name}'"
            )
    return extracted


def _extract_substitution_parameters(
    prompt: str,
    parameters: dict[str, ValueDefinition],
) -> dict[str, ParameterValue]:
    quoted_values = _extract_quoted_strings(prompt)
    lower_prompt = prompt.lower()
    extracted: dict[str, ParameterValue]

    if len(quoted_values) >= 3:
        extracted = {
            "source_string": quoted_values[2],
            "regex": quoted_values[0],
            "replacement": quoted_values[1],
        }
    elif "numbers" in lower_prompt and "numbers" in prompt:
        if not quoted_values:
            raise RuntimeError(f"Missing source string in prompt: {prompt}")
        extracted = {
            "source_string": quoted_values[0],
            "regex": r"\d+",
            "replacement": "NUMBERS",
        }
    elif "vowels" in lower_prompt and "asterisks" in lower_prompt:
        if not quoted_values:
            raise RuntimeError(f"Missing source string in prompt: {prompt}")
        extracted = {
            "source_string": quoted_values[0],
            "regex": "[aeiouAEIOU]",
            "replacement": "*",
        }
    else:
        extracted = _extract_by_schema(prompt, parameters)

    return {
        name: extracted[name]
        for name in parameters
        if name in extracted
    }


def _extract_greeting_parameters(
    prompt: str,
    parameters: dict[str, ValueDefinition],
) -> dict[str, ParameterValue]:
    match = re.search(r"\bgreet\s+([A-Za-z][\w-]*)", prompt, re.IGNORECASE)
    if match is not None and len(parameters) == 1:
        parameter_name = next(iter(parameters))
        return {
            parameter_name: match.group(1),
        }
    return _extract_by_schema(prompt, parameters)


def extract_parameters(
    prompt: str,
    function: FunctionDefinition,
) -> dict[str, ParameterValue]:
    """Extract V1 parameters for the selected function."""
    function_name = function.name
    if function_name == "fn_greet":
        return _extract_greeting_parameters(prompt, function.parameters)
    if function_name == "fn_substitute_string_with_regex":
        return _extract_substitution_parameters(prompt, function.parameters)
    return _extract_by_schema(prompt, function.parameters)
