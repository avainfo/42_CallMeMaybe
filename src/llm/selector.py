"""Constrain model-generated function names to the supplied catalogue."""

from typing import Any

from src.decoding.decoder import ConstrainedDecoder, TraceCallback
from src.decoding.grammar import ChoiceGrammar
from src.llm.prompts import tool_prompt
from src.io_utils import schema_string
from src.models import FunctionDefinition


def select_function(
    user_prompt: str,
    functions: list[FunctionDefinition],
    client: Any,
    trace: TraceCallback | None = None,
) -> FunctionDefinition:
    """Generate a schema-permitted name using Qwen's native tool-
    call format."""
    if not functions:
        raise RuntimeError("No function definitions available")
    grammar = ChoiceGrammar(
        choices=[
            schema_string(function.name).encode("ascii")
            for function in functions
        ]
    )
    name = ConstrainedDecoder().generate(
        tool_prompt(user_prompt, functions),
        grammar,
        client,
        trace=trace,
    )
    return next(function for function in functions if function.name == name)
