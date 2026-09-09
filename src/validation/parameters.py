"""Strict validation for extracted function parameters."""

from src.models import FunctionDefinition, ParameterValue


def _validate_type(
    parameter_name: str,
    expected_type: str,
    value: ParameterValue,
) -> None:
    if expected_type == "string":
        if not isinstance(value, str):
            raise RuntimeError(
                f"Parameter '{parameter_name}' must be string, "
                f"got {type(value).__name__}"
            )
        return
    if expected_type == "number":
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise RuntimeError(
                f"Parameter '{parameter_name}' must be number, "
                f"got {type(value).__name__}"
            )
        return
    if expected_type == "boolean":
        if not isinstance(value, bool):
            raise RuntimeError(
                f"Parameter '{parameter_name}' must be boolean, "
                f"got {type(value).__name__}"
            )
        return
    raise RuntimeError(
        f"Unsupported parameter type '{expected_type}' for "
        f"parameter '{parameter_name}'"
    )


def validate_parameters(
    function: FunctionDefinition,
    parameters: dict[str, ParameterValue],
) -> None:
    """Validate exact parameter names and values."""
    expected_names = set(function.parameters.keys())
    actual_names = set(parameters.keys())

    missing_names = sorted(expected_names - actual_names)
    if missing_names:
        missing_text = ", ".join(missing_names)
        raise RuntimeError(
            f"Missing parameter(s) for {function.name}: {missing_text}"
        )

    extra_names = sorted(actual_names - expected_names)
    if extra_names:
        extra_text = ", ".join(extra_names)
        raise RuntimeError(
            f"Unexpected parameter(s) for {function.name}: {extra_text}"
        )

    for parameter_name, parameter_definition in function.parameters.items():
        _validate_type(
            parameter_name,
            parameter_definition.type,
            parameters[parameter_name],
        )
