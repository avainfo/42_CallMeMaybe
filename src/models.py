"""Validated models for the CallMeMaybe input and output files."""

from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, RootModel

NonEmptyString = Annotated[str, Field(min_length=1)]
ParameterValue = str | int | float | bool


class ValueDefinition(BaseModel):
    """Describe the JSON type of a parameter or return value."""

    model_config = ConfigDict(extra="forbid")

    type: NonEmptyString


class FunctionDefinition(BaseModel):
    """Describe one function made available to the future LLM pipeline."""

    model_config = ConfigDict(extra="forbid")

    name: NonEmptyString
    description: NonEmptyString
    parameters: dict[NonEmptyString, ValueDefinition]
    returns: ValueDefinition


class InputPrompt(BaseModel):
    """Represent one natural-language prompt from the input file."""

    model_config = ConfigDict(extra="forbid")

    prompt: str


class FunctionCallResult(BaseModel):
    """Represent one generated function-call output entry."""

    model_config = ConfigDict(extra="forbid")

    prompt: str
    name: NonEmptyString
    parameters: dict[str, ParameterValue]


class FunctionDefinitions(RootModel[list[FunctionDefinition]]):
    """Represent the top-level array of function definitions."""


class InputPrompts(RootModel[list[InputPrompt]]):
    """Represent the top-level array of input prompts."""
