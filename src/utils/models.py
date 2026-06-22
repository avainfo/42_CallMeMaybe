"""Data models for CallMeMaybe."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

JsonType = Literal["string", "number", "boolean"]
JsonValue = str | int | float | bool


class ParameterDefinition(BaseModel):
    """Definition of one function parameter."""

    model_config = ConfigDict(extra="forbid")

    type: JsonType


class ReturnDefinition(BaseModel):
    """Definition of a function return type."""

    model_config = ConfigDict(extra="forbid")

    type: JsonType


class FunctionDefinition(BaseModel):
    """Definition of one callable function."""

    model_config = ConfigDict(extra="forbid")

    name: str
    description: str
    parameters: dict[str, ParameterDefinition]
    returns: ReturnDefinition


class InputPrompt(BaseModel):
    """Input prompt to process."""

    model_config = ConfigDict(extra="forbid")

    prompt: str


class FunctionCallResult(BaseModel):
    """Result produced by the function calling pipeline."""

    model_config = ConfigDict(extra="forbid")

    prompt: str
    name: str
    parameters: dict[str, JsonValue] = Field(default_factory=dict)
