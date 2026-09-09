"""Tests for V1 parameter extraction."""

from src.arguments.extractor import extract_parameters
from src.models import FunctionDefinition, ValueDefinition


def _function(
    name: str,
    parameters: dict[str, str],
) -> FunctionDefinition:
    return FunctionDefinition(
        name=name,
        description=f"{name} description",
        parameters={
            key: ValueDefinition(type=value)
            for key, value in parameters.items()
        },
        returns=ValueDefinition(type="string"),
    )


def test_extract_numeric_parameters_in_order() -> None:
    function = _function(
        "fn_add_numbers",
        {"a": "number", "b": "number"},
    )

    parameters = extract_parameters(
        "What is the sum of 265 and 345?",
        function,
    )

    assert parameters == {"a": 265, "b": 345}


def test_extract_generic_numeric_parameters_from_schema_order() -> None:
    function = _function(
        "fn_scale_range",
        {"start": "number", "end": "number", "factor": "number"},
    )

    parameters = extract_parameters(
        "Scale values from -2 to 12.5 with factor 3",
        function,
    )

    assert parameters == {"start": -2, "end": 12.5, "factor": 3}


def test_extract_single_quoted_string() -> None:
    function = _function("fn_reverse_string", {"s": "string"})

    parameters = extract_parameters("Reverse the string 'hello'", function)

    assert parameters == {"s": "hello"}


def test_extract_double_quoted_string() -> None:
    function = _function("fn_reverse_string", {"s": "string"})

    parameters = extract_parameters('Reverse the string "world"', function)

    assert parameters == {"s": "world"}


def test_extract_generic_quoted_strings_in_schema_order() -> None:
    function = _function(
        "fn_join_strings",
        {"first": "string", "second": "string"},
    )

    parameters = extract_parameters(
        'Join "hello" with "world"',
        function,
    )

    assert parameters == {"first": "hello", "second": "world"}


def test_extract_single_unquoted_string_uses_last_useful_segment() -> None:
    function = _function("fn_greet_person", {"name": "string"})

    parameters = extract_parameters("Send a greeting to marvin", function)

    assert parameters == {"name": "marvin"}


def test_extract_boolean_parameter_from_common_words() -> None:
    function = _function("fn_set_feature", {"enabled": "boolean"})

    parameters = extract_parameters("Set feature enabled", function)

    assert parameters == {"enabled": True}


def test_extract_regex_numbers_substitution() -> None:
    function = _function(
        "fn_substitute_string_with_regex",
        {
            "source_string": "string",
            "regex": "string",
            "replacement": "string",
        },
    )

    parameters = extract_parameters(
        'Replace all numbers in "Hello 34 I\'m 233 years old" with NUMBERS',
        function,
    )

    assert parameters == {
        "source_string": "Hello 34 I'm 233 years old",
        "regex": r"\d+",
        "replacement": "NUMBERS",
    }


def test_extract_regex_vowels_substitution() -> None:
    function = _function(
        "fn_substitute_string_with_regex",
        {
            "source_string": "string",
            "regex": "string",
            "replacement": "string",
        },
    )

    parameters = extract_parameters(
        "Replace all vowels in 'Programming is fun' with asterisks",
        function,
    )

    assert parameters == {
        "source_string": "Programming is fun",
        "regex": "[aeiouAEIOU]",
        "replacement": "*",
    }


def test_extract_regex_word_substitution() -> None:
    function = _function(
        "fn_substitute_string_with_regex",
        {
            "source_string": "string",
            "regex": "string",
            "replacement": "string",
        },
    )

    parameters = extract_parameters(
        "Substitute the word 'cat' with 'dog' in "
        "'The cat sat on the mat with another cat'",
        function,
    )

    assert parameters == {
        "source_string": "The cat sat on the mat with another cat",
        "regex": "cat",
        "replacement": "dog",
    }
