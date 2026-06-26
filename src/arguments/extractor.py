"""Argument extraction for selected function calls."""

import re

from src.utils.models import FunctionDefinition, JsonValue

NUMBER_PATTERN = re.compile(r"-?\d+(?:\.\d+)?")


def extract_parameters(
    user_prompt: str,
    function: FunctionDefinition,
) -> dict[str, JsonValue]:
    """Extract function parameters from a user prompt.

    Args:
        user_prompt: Natural-language user request.
        function: Selected function definition.

    Returns:
        Extracted parameters matching the selected function schema.
    """
    if function.name == "fn_add_numbers":
        return extract_number_parameters(user_prompt, function)

    if function.name == "fn_get_square_root":
        return extract_number_parameters(user_prompt, function)

    if function.name == "fn_greet":
        return extract_greet_parameters(user_prompt, function)

    if function.name == "fn_reverse_string":
        return extract_reverse_string_parameters(user_prompt, function)

    if function.name == "fn_substitute_string_with_regex":
        return extract_regex_substitution_parameters(user_prompt, function)

    return build_default_parameters(function)


def extract_number_parameters(
    user_prompt: str,
    function: FunctionDefinition,
) -> dict[str, JsonValue]:
    """Extract numeric parameters from a prompt."""
    numbers = [
        parse_number(match)
        for match in NUMBER_PATTERN.findall(user_prompt)
    ]
    parameters: dict[str, JsonValue] = {}
    number_index = 0

    for name, definition in function.parameters.items():
        if definition.type != "number":
            parameters[name] = default_value_for_type(definition.type)
            continue

        if number_index < len(numbers):
            parameters[name] = numbers[number_index]
        else:
            parameters[name] = 0.0

        number_index += 1

    return parameters


def extract_greet_parameters(
    user_prompt: str,
    function: FunctionDefinition,
) -> dict[str, JsonValue]:
    """Extract a name parameter from a greeting request."""
    quoted = extract_first_quoted_string(user_prompt)

    if quoted is not None:
        value = quoted
    else:
        words = user_prompt.strip().split()
        value = words[-1] if words else ""

    return fill_single_string_parameter(function, value)


def extract_reverse_string_parameters(
    user_prompt: str,
    function: FunctionDefinition,
) -> dict[str, JsonValue]:
    """Extract a string parameter from a reverse-string request."""
    quoted = extract_first_quoted_string(user_prompt)
    value = quoted if quoted is not None else ""
    return fill_single_string_parameter(function, value)


def extract_regex_substitution_parameters(
    user_prompt: str,
    function: FunctionDefinition,
) -> dict[str, JsonValue]:
    """Extract regex substitution parameters from a prompt."""
    quoted_strings = extract_all_quoted_strings(user_prompt)
    lower_prompt = user_prompt.lower()

    source_string = quoted_strings[-1] if quoted_strings else ""
    regex = ""
    replacement = ""

    if "all numbers" in lower_prompt:
        regex = r"\d+"
        replacement = "NUMBERS"

    elif "all vowels" in lower_prompt:
        regex = r"[aeiouAEIOU]"
        replacement = "*"

    elif len(quoted_strings) >= 3:
        regex = re.escape(quoted_strings[0])
        replacement = quoted_strings[1]
        source_string = quoted_strings[2]

    return fill_named_string_parameters(
        function,
        {
            "source_string": source_string,
            "regex": regex,
            "replacement": replacement,
        },
    )


def fill_single_string_parameter(
    function: FunctionDefinition,
    value: str,
) -> dict[str, JsonValue]:
    """Fill all string parameters with one value."""
    parameters: dict[str, JsonValue] = {}

    for name, definition in function.parameters.items():
        if definition.type == "string":
            parameters[name] = value
        else:
            parameters[name] = default_value_for_type(definition.type)

    return parameters


def fill_named_string_parameters(
    function: FunctionDefinition,
    values: dict[str, str],
) -> dict[str, JsonValue]:
    """Fill string parameters by name."""
    parameters: dict[str, JsonValue] = {}

    for name, definition in function.parameters.items():
        if definition.type == "string":
            parameters[name] = values.get(name, "")
        else:
            parameters[name] = default_value_for_type(definition.type)

    return parameters


def build_default_parameters(
    function: FunctionDefinition,
) -> dict[str, JsonValue]:
    """Build schema-valid default parameters."""
    return {
        name: default_value_for_type(definition.type)
        for name, definition in function.parameters.items()
    }


def default_value_for_type(parameter_type: str) -> JsonValue:
    """Return a default JSON value for a parameter type."""
    if parameter_type == "string":
        return ""

    if parameter_type == "number":
        return 0.0

    if parameter_type == "boolean":
        return False

    return ""


def parse_number(value: str) -> int | float:
    """Parse a number string as int or float."""
    if "." in value:
        return float(value)

    return int(value)


def extract_all_quoted_strings(text: str) -> list[str]:
    """Extract all single-quoted or double-quoted strings."""
    matches = re.findall(r"'([^']*)'|\"([^\"]*)\"", text)
    return [first or second for first, second in matches]


def extract_first_quoted_string(text: str) -> str | None:
    """Extract the first quoted string from text."""
    values = extract_all_quoted_strings(text)
    return values[0] if values else None
