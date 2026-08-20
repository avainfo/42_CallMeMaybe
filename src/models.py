"""Validated models for the CallMeMaybe input files."""

from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, RootModel

NonEmptyString = Annotated[str, Field(min_length=1)]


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


class FunctionDefinitions(RootModel[list[FunctionDefinition]]):
    """Represent the top-level array of function definitions."""


class InputPrompts(RootModel[list[InputPrompt]]):
    """Represent the top-level array of input prompts."""
