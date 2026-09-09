"""Select the best function name with LLM continuation scoring."""

from src.llm.client import LLMClient
from src.models import FunctionDefinition


def build_selection_prompt(
    user_prompt: str,
    functions: list[FunctionDefinition],
) -> str:
    """Build the internal instruction prompt used for candidate scoring."""
    lines = [
        "Select the single best function for the user request.",
        "Available functions:",
    ]
    for function in functions:
        parameter_names = ", ".join(function.parameters.keys()) or "none"
        lines.append(
            f"- {function.name}: {function.description} "
            f"Parameters: {parameter_names}."
        )
    lines.extend(
        [
            f"User request: {user_prompt}",
            "Best function name:",
        ]
    )
    return "\n".join(lines)


def select_function(
    user_prompt: str,
    functions: list[FunctionDefinition],
    client: LLMClient,
) -> FunctionDefinition:
    """Select the function whose name is the best LLM-scored continuation."""
    if not functions:
        raise RuntimeError("No function definitions available")

    selection_prompt = build_selection_prompt(user_prompt, functions)
    scored_functions = [
        (
            client.score_continuation(selection_prompt, f" {function.name}"),
            function,
        )
        for function in functions
    ]
    return max(scored_functions, key=lambda item: item[0])[1]
