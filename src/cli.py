"""Command-line foundation for CallMeMaybe Phase 1."""

import argparse
import sys
from pathlib import Path
from typing import Sequence

from src.io_utils import load_function_definitions, load_input_prompts

DEFAULT_FUNCTIONS_PATH = Path("data/input/functions_definition.json")
DEFAULT_INPUT_PATH = Path("data/input/function_calling_tests.json")
DEFAULT_OUTPUT_PATH = Path("data/output/function_calling_results.json")


def build_parser() -> argparse.ArgumentParser:
    """Build the project's command-line argument parser.

    Returns:
        A configured argument parser.
    """
    parser = argparse.ArgumentParser(
        description="Validate CallMeMaybe function definitions and prompts."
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
        help="future function-calling results JSON file",
    )
    return parser


def run(argv: Sequence[str] | None = None) -> int:
    """Parse arguments and validate both Phase 1 input files.

    Args:
        argv: Optional arguments used instead of the process arguments.

    Returns:
        A process-style status code.
    """
    arguments = build_parser().parse_args(argv)
    functions = load_function_definitions(arguments.functions_definition)
    prompts = load_input_prompts(arguments.input)
    print(
        f"Inputs loaded successfully: {len(functions)} function definitions "
        f"and {len(prompts)} prompts."
    )
    print(f"Phase 1 complete; no output written to {arguments.output}.")
    return 0


def main() -> None:
    """Run the CLI while keeping expected errors user-friendly."""
    try:
        status = run()
    except RuntimeError as error:
        print(f"Error: {error}", file=sys.stderr)
        status = 1
    raise SystemExit(status)
