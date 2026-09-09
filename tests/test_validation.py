"""Tests for strict parameter validation."""

import pytest

from src.models import FunctionDefinition, ParameterValue, ValueDefinition
from src.validation.parameters import validate_parameters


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
