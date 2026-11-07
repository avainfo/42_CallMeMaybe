"""Tests for strict parameter validation."""

import pytest

from src.models import FunctionDefinition, ParameterValue, ValueDefinition
from src.validation.parameters import normalize_parameters, validate_parameters


def _function() -> FunctionDefinition:
    return FunctionDefinition(
        name="fn_example",
        description="Example function.",
        parameters={
            "name": ValueDefinition(type="string"),
            "count": ValueDefinition(type="number"),
            "enabled": ValueDefinition(type="boolean"),
        },
        returns=ValueDefinition(type="string"),
    )


def test_validate_parameters_accepts_exact_schema() -> None:
    parameters: dict[str, ParameterValue] = {
        "name": "ada",
        "count": 3,
        "enabled": True,
    }

    validate_parameters(_function(), parameters)


def test_validate_parameters_rejects_missing_key() -> None:
    parameters: dict[str, ParameterValue] = {
        "name": "ada",
        "count": 3,
    }

    with pytest.raises(RuntimeError, match="Missing parameter"):
        validate_parameters(_function(), parameters)


def test_validate_parameters_rejects_extra_key() -> None:
    parameters: dict[str, ParameterValue] = {
        "name": "ada",
        "count": 3,
        "enabled": True,
        "extra": "value",
    }

    with pytest.raises(RuntimeError, match="Unexpected parameter"):
        validate_parameters(_function(), parameters)


def test_validate_parameters_rejects_wrong_type() -> None:
    parameters: dict[str, ParameterValue] = {
        "name": "ada",
        "count": "3",
        "enabled": True,
    }

    with pytest.raises(RuntimeError, match="must be number"):
        validate_parameters(_function(), parameters)


def test_validate_parameters_rejects_bool_as_number() -> None:
    parameters: dict[str, ParameterValue] = {
        "name": "ada",
        "count": False,
        "enabled": True,
    }

    with pytest.raises(RuntimeError, match="must be number"):
        validate_parameters(_function(), parameters)


def test_normalize_parameters_converts_number_to_float() -> None:
    """Convert exactly representable integers declared as numbers."""
    parameters: dict[str, ParameterValue] = {
        "name": "ada",
        "count": 3,
        "enabled": True,
    }

    result = normalize_parameters(_function(), parameters)

    assert result["count"] == 3.0
    assert type(result["count"]) is float
    assert type(result["enabled"]) is bool
    assert type(parameters["count"]) is int


def test_normalize_parameters_preserves_float() -> None:
    """Keep existing floating-point values unchanged."""
    parameters: dict[str, ParameterValue] = {
        "name": "ada",
        "count": 2.5,
        "enabled": False,
    }

    result = normalize_parameters(_function(), parameters)

    assert result["count"] == 2.5
    assert type(result["count"]) is float


def test_normalize_parameters_preserves_precision() -> None:
    """Do not round integers beyond float's exact precision."""
    large = 2**53 + 1
    parameters: dict[str, ParameterValue] = {
        "name": "ada",
        "count": large,
        "enabled": False,
    }

    result = normalize_parameters(_function(), parameters)

    assert result["count"] == large
    assert type(result["count"]) is int


def test_normalize_parameters_handles_float_overflow() -> None:
    """Keep integers that cannot be represented as finite floats."""
    large = 10**400
    parameters: dict[str, ParameterValue] = {
        "name": "ada",
        "count": large,
        "enabled": False,
    }

    result = normalize_parameters(_function(), parameters)

    assert result["count"] == large
    assert type(result["count"]) is int
