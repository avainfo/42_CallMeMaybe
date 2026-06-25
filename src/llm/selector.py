"""Function selection using the provided LLM client."""

from src.llm.client import LLMClient
from src.utils.models import FunctionDefinition


def build_function_selection_prompt(
    user_prompt: str,
    functions: list[FunctionDefinition],
) -> str:
    """Build the prompt used to select a function.

    Args:
        user_prompt: User request to classify.
        functions: Available function definitions.

    Returns:
        Prompt sent to the LLM.
    """
    lines = [
        "You must choose the best function for the user request.",
        "Answer with only one function name.",
        "",
        "Available functions:",
    ]

    for function in functions:
        parameter_names = ", ".join(function.parameters.keys())
        lines.append(f"- {function.name}: {function.description}")
        lines.append(f"  parameters: {parameter_names}")

    lines.extend(
        [
            "",
            f"User request: {user_prompt}",
            "Function name:",
        ]
    )

    return "\n".join(lines)


def score_function_name(
    client: LLMClient,
    selection_prompt: str,
    function_name: str,
) -> float:
    """Score a function name as the next answer.

    Args:
        client: LLM client.
        selection_prompt: Prompt asking for a function name.
        function_name: Candidate function name.

    Returns:
        Best score for the candidate name.
    """
    without_space = client.log_probability_of_continuation(
        selection_prompt,
        function_name,
    )
    with_space = client.log_probability_of_continuation(
        selection_prompt,
        f" {function_name}",
    )

    return max(without_space, with_space)


def select_function(
    client: LLMClient,
    user_prompt: str,
    functions: list[FunctionDefinition],
) -> FunctionDefinition:
    """Select the most likely function for a user prompt.

    Args:
        client: LLM client.
        user_prompt: User request.
        functions: Available function definitions.

    Returns:
        Selected function definition.

    Raises:
        RuntimeError: If no function is available.
    """
    if not functions:
        raise RuntimeError("No function definition available")

    selection_prompt = build_function_selection_prompt(user_prompt, functions)

    best_function = functions[0]
    best_score = float("-inf")

    for function in functions:
        score = score_function_name(
            client,
            selection_prompt,
            function.name,
        )

        if score > best_score:
            best_score = score
            best_function = function

    return best_function
