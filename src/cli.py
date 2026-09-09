"""Command-line entry point for the CallMeMaybe pipeline."""

import argparse
import sys
from pathlib import Path
from typing import Sequence

from src.arguments.extractor import extract_parameters
from src.io_utils import load_function_definitions, load_input_prompts
from src.io_utils import write_json
from src.llm.client import LLMClient
from src.llm.selector import select_function
from src.models import FunctionCallResult
from src.validation.parameters import validate_parameters

DEFAULT_FUNCTIONS_PATH = Path("data/input/functions_definition.json")
DEFAULT_INPUT_PATH = Path("data/input/function_calling_tests.json")
DEFAULT_OUTPUT_PATH = Path("data/output/function_calling_results.json")


def build_parser() -> argparse.ArgumentParser:
    """Build the project's command-line argument parser.

    Returns:
        A configured argument parser.
    """
    parser = argparse.ArgumentParser(
        description="Generate function-calling results from prompt inputs."
    )
    parser.add_argument(
        "--functions_definition",
        type=Path,
        default=DEFAULT_FUNCTIONS_PATH,
        help="function definitions JSON file",
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=DEFAULT_INPUT_PATH,
        help="input prompts JSON file",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT_PATH,
        help="function-calling results JSON file",
    )
    return parser


def run(argv: Sequence[str] | None = None) -> int:
    """Parse arguments and run the function-calling pipeline.

    Args:
        argv: Optional arguments used instead of the process arguments.

    Returns:
        A process-style status code.
    """
    arguments = build_parser().parse_args(argv)
    functions = load_function_definitions(arguments.functions_definition)
    prompts = load_input_prompts(arguments.input)
    client = LLMClient()
    results: list[FunctionCallResult] = []

    for prompt in prompts:
        selected_function = select_function(prompt.prompt, functions, client)
        parameters = extract_parameters(prompt.prompt, selected_function)
        validate_parameters(selected_function, parameters)
        results.append(
            FunctionCallResult(
                prompt=prompt.prompt,
                name=selected_function.name,
                parameters=parameters,
            )
        )

    output_data = [
        result.model_dump(mode="json", by_alias=False) for result in results
    ]
    write_json(arguments.output, output_data)
    print(
        f"Wrote {len(results)} function-calling results "
        f"to {arguments.output}."
    )
    return 0


def main() -> None:
    """Run the CLI while keeping expected errors user-friendly."""
    try:
        status = run()
    except RuntimeError as error:
        print(f"Error: {error}", file=sys.stderr)
        status = 1
    raise SystemExit(status)
