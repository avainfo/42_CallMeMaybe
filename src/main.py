import json
from pathlib import Path
from typing import Literal

from pydantic import BaseModel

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


def main():
    print("Hello world")
    functions = load_functions_definition(Path("data/input/functions_definition.json"))

    for function in functions:
        print(function.name)
        print(function.description)
        print(function.parameters)
