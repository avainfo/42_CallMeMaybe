"""Command-line entrypoint for the CallMeMaybe project."""

import argparse
import sys
from pathlib import Path
from typing import Sequence, cast

from src.arguments.extractor import extract_parameters
from src.helpers.file_helper import (
    load_functions_definition,
    load_input_prompts,
    write_results,
)
from src.llm.client import LLMClient
from src.llm.selector import select_function
from src.utils.models import (
    FunctionCallResult,
    FunctionDefinition,
    InputPrompt,
    JsonType,
    JsonValue,
)

DEFAULT_FUNCTIONS_PATH = "data/input/functions_definition.json"
DEFAULT_INPUT_PATH = "data/input/function_calling_tests.json"
DEFAULT_OUTPUT_PATH = "data/output/function_calling_results.json"


def parse_args(argv: Sequence[str] | None = None) -> tuple[Path, Path, Path]:
    """Parse command-line arguments.

    Args:
        argv: Optional argument list, mostly useful for tests.

    Returns:
        The function definition, input, and output paths.
    """
    parser = argparse.ArgumentParser(
        description="Translate natural-language prompts into function calls."
    )
    parser.add_argument(
        "--functions_definition",
        default=DEFAULT_FUNCTIONS_PATH,
        help="Path to the available function definitions JSON file.",
    )
    parser.add_argument(
        "--input",
        default=DEFAULT_INPUT_PATH,
        help="Path to the input prompts JSON file.",
    )
    parser.add_argument(
        "--output",
        default=DEFAULT_OUTPUT_PATH,
        help="Path where the output JSON file will be written.",
    )

    args = parser.parse_args(argv)
    functions_path = Path(cast(str, args.functions_definition))
    input_path = Path(cast(str, args.input))
    output_path = Path(cast(str, args.output))
    return functions_path, input_path, output_path


def default_value_for_type(json_type: JsonType) -> JsonValue:
    """Return a schema-valid placeholder value for a JSON type.

    Args:
        json_type: Type declared in the function definition.

    Returns:
        A placeholder value matching the expected type.
    """
    if json_type == "string":
        return ""
    if json_type == "number":
        return 0.0
    return False


def build_placeholder_result(
    prompt: InputPrompt,
    function: FunctionDefinition,
) -> FunctionCallResult:
    """Build a temporary schema-valid result for one prompt.

    This is only a pipeline placeholder. The real LLM selection and argument
    extraction will replace this function later.

    Args:
        prompt: Input prompt being processed.
        function: Temporary selected function definition.

    Returns:
        A schema-valid function call result.
    """
    parameters = {
        name: default_value_for_type(parameter.type)
        for name, parameter in function.parameters.items()
    }
    return FunctionCallResult(
        prompt=prompt.prompt,
        name=function.name,
        parameters=parameters,
    )


def build_placeholder_results(
    functions: list[FunctionDefinition],
    prompts: list[InputPrompt],
) -> list[FunctionCallResult]:
    """Build temporary results for all prompts.

    Args:
        functions: Available function definitions.
        prompts: Input prompts to process.

    Returns:
        One placeholder result per prompt.

    Raises:
        RuntimeError: If no function definition is available.
    """
    if not functions:
        raise RuntimeError("No function definition available")

    selected_function = functions[0]
    return [build_placeholder_result(p, selected_function) for p in prompts]


def build_llm_selected_results(
    functions: list[FunctionDefinition],
    prompts: list[InputPrompt],
    client: LLMClient,
) -> list[FunctionCallResult]:
    """Build results by selecting functions and extracting parameters.

    Args:
        functions: Available function definitions.
        prompts: Input prompts to process.
        client: LLM client.

    Returns:
        One result per prompt.
    """
    results: list[FunctionCallResult] = []

    for prompt in prompts:
        selected_function = select_function(
            client,
            prompt.prompt,
            functions,
        )
        parameters = extract_parameters(
            prompt.prompt,
            selected_function,
        )
        result = FunctionCallResult(
            prompt=prompt.prompt,
            name=selected_function.name,
            parameters=parameters,
        )
        results.append(result)

    return results


def run(argv: Sequence[str] | None = None) -> None:
    """Run the current CallMeMaybe pipeline.

    Args:
        argv: Optional argument list, mostly useful for tests.
    """
    functions_path, input_path, output_path = parse_args(argv)
    functions = load_functions_definition(functions_path)
    prompts = load_input_prompts(input_path)
    client = LLMClient()
    results = build_llm_selected_results(functions, prompts, client)
    write_results(output_path, results)


def run_llm_smoke_test() -> None:
    """Run a temporary LLM smoke test."""
    client = LLMClient()
    client.smoke_test("What is the sum of 2 and 3? Answer:")


def main() -> None:
    """Execute the program and report user-facing errors cleanly."""
    try:
        run()
    except RuntimeError as error:
        print(f"Error: {error}", file=sys.stderr)
        raise SystemExit(1) from error


if __name__ == "__main__":
    main()
