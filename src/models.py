"""Strict, bounded Pydantic schemas for every pipeline boundary."""

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, RootModel, model_validator

NonEmptyString = Annotated[str, Field(min_length=1, max_length=256)]
ScalarType = Literal["string", "number", "integer", "boolean", "null"]
ParameterValue = str | int | float | bool | None


class ValueDefinition(BaseModel):
    """Describe one supported scalar and its optional semantic description."""

    model_config = ConfigDict(extra="forbid", strict=True)
    type: ScalarType
    description: str = Field(default="", max_length=4096)


class FunctionDefinition(BaseModel):
    """Describe a callable, with all parameters required and no extra keys."""

    model_config = ConfigDict(extra="forbid", strict=True)
    name: NonEmptyString
    description: str = Field(min_length=1, max_length=4096)
    parameters: dict[NonEmptyString, ValueDefinition] = Field(max_length=32)
    returns: ValueDefinition


class InputPrompt(BaseModel):
    """Represent a bounded natural-language request, including empty text."""

    model_config = ConfigDict(extra="forbid", strict=True)
    prompt: str = Field(max_length=16384)


class FunctionCallResult(BaseModel):
    """Represent a call whose schema is checked before serialization."""

    model_config = ConfigDict(
        extra="forbid", strict=True, allow_inf_nan=False,
    )
    prompt: str
    name: NonEmptyString
    parameters: dict[str, ParameterValue]


class FunctionDefinitions(RootModel[list[FunctionDefinition]]):
    """Validate a nonempty catalogue with unique function names."""

    @model_validator(mode="after")
    def unique_names(self) -> "FunctionDefinitions":
        """Reject empty, oversized, or ambiguous catalogues
        before loading AI."""
        names = [function.name for function in self.root]
        if not 1 <= len(names) <= 128:
            raise ValueError("Expected between 1 and 128 functions")
        if len(set(names)) != len(names):
            raise ValueError("Function names must be unique")
        return self


class InputPrompts(RootModel[list[InputPrompt]]):
    """Validate a batch of natural-language requests."""
