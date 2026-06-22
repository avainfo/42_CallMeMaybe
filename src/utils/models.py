"""Pydantic models used by the CallMeMaybe pipeline."""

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
    """Natural-language prompt to process."""

    model_config = ConfigDict(extra="forbid")

    prompt: str


class FunctionCallResult(BaseModel):
    """Structured function call produced for one prompt."""

    model_config = ConfigDict(extra="forbid")

    prompt: str
    name: str
    parameters: dict[str, JsonValue] = Field(default_factory=dict)
