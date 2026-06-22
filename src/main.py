import argparse
import json
from pathlib import Path
from typing import Literal

from pydantic import BaseModel

from src.helpers.file_helper import check_file, create_file

JsonType = Literal["string", "number", "boolean"]


class ParameterDefinition(BaseModel):
    type: JsonType


class ReturnDefinition(BaseModel):
    type: JsonType


class FunctionDefinition(BaseModel):
    name: str
    description: str
    parameters: dict[str, ParameterDefinition]
    returns: ReturnDefinition


def load_functions_definition(path: Path) -> list[FunctionDefinition]:
    with path.open("r", encoding="utf-8") as file:
        raw_data = json.load(file)

    return [FunctionDefinition.model_validate(item) for item in raw_data]


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Run CallMeMaybe, a constrained function-calling "
            + "pipeline that reads function definitions and input "
            + "prompts, selects the appropriate function, generates "
            + "valid arguments, and writes the results to a JSON output file."
        )
    )
    parser.add_argument(
        "--functions_definition",
        type=str,
        default="data/input/functions_definition.json",
        help=(
            "Path to the JSON file containing the available function "
            + "definitions. Defaults to data/input/functions_definition.json."
        ),
    )
    parser.add_argument(
        "--input",
        type=str,
        default="data/input/function_calling_tests.json",
        help=(
            "Path to the JSON file containing the input prompts to process. "
            + "Defaults to data/input/function_calling_tests.json."
        ),
    )
    parser.add_argument(
        "--output",
        type=str,
        default="data/output/function_calling_results.json",
        help=(
            "Path where the generated function-calling results will be "
            + "written as JSON. Defaults to "
            "data/output/function_calling_results.json."
        ),
    )

    _args = parser.parse_args()

    print(_args)

    print("FunctionDefinition:", check_file(_args.functions_definition))
    print("Input:", check_file(_args.input))
    print("Output:", check_file(_args.output))

    create_file(_args.output)
    #
    # path = Path("data/input/functions_definition.json")
    # functions = load_functions_definition(path)
    #
    # for function in functions:
    #     print(function.name)
    #     print(function.description)
    #     print(function.parameters)
