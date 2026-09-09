"""V1 deterministic parameter extraction for selected functions."""

import re

from src.models import FunctionDefinition, ParameterValue

NUMBER_PATTERN = re.compile(r"-?\d+(?:\.\d+)?")
QUOTED_PATTERN = re.compile(
    r"'([^']*)'|\"([^\"]*)\""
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


def _extract_first_quoted_string(prompt: str) -> str:
    match = QUOTED_PATTERN.search(prompt)
    if match is None:
        raise RuntimeError(f"Missing quoted string in prompt: {prompt}")
    first, second = match.groups()
    return first if first is not None else second


def _extract_greeting_name(prompt: str) -> str:
    match = re.search(r"\bgreet\s+([A-Za-z][\w-]*)", prompt, re.IGNORECASE)
    if match is None:
        raise RuntimeError(f"Missing greeting name in prompt: {prompt}")
    return match.group(1)


def _extract_substitution_parameters(prompt: str) -> dict[str, ParameterValue]:
    quoted_values = [
        value
        for match in QUOTED_PATTERN.finditer(prompt)
        for value in match.groups()
        if value is not None
    ]
    lower_prompt = prompt.lower()

    if "numbers" in lower_prompt and "numbers" in prompt:
        return {
            "source_string": quoted_values[0],
            "regex": r"\d+",
            "replacement": "NUMBERS",
        }
    if "vowels" in lower_prompt and "asterisks" in lower_prompt:
        return {
            "source_string": quoted_values[0],
            "regex": "[aeiouAEIOU]",
            "replacement": "*",
        }
    if (
        "substitute" in lower_prompt
        and "with" in lower_prompt
        and len(quoted_values) >= 3
    ):
        return {
            "source_string": quoted_values[2],
            "regex": quoted_values[0],
            "replacement": quoted_values[1],
        }
    raise RuntimeError(f"Unsupported substitution prompt: {prompt}")


def extract_parameters(
    prompt: str,
    function: FunctionDefinition,
) -> dict[str, ParameterValue]:
    """Extract V1 parameters for the selected function."""
    function_name = function.name
    if function_name == "fn_add_numbers":
        numbers = _extract_numbers(prompt)
        if len(numbers) < 2:
            raise RuntimeError(
                f"Missing numbers for {function_name}: {prompt}"
            )
        return {"a": numbers[0], "b": numbers[1]}
    if function_name == "fn_get_square_root":
        numbers = _extract_numbers(prompt)
        if not numbers:
            raise RuntimeError(f"Missing number for {function_name}: {prompt}")
        return {"a": numbers[0]}
    if function_name == "fn_greet":
        return {"name": _extract_greeting_name(prompt)}
    if function_name == "fn_reverse_string":
        return {"s": _extract_first_quoted_string(prompt)}
    if function_name == "fn_substitute_string_with_regex":
        return _extract_substitution_parameters(prompt)
    raise RuntimeError(f"Unsupported function selected: {function_name}")
