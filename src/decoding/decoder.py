"""Greedy decoding with an exact, lazily evaluated JSON token mask."""

from typing import Any, Callable

import numpy as np
from pydantic import BaseModel, Field

from src.decoding.grammar import ChoiceGrammar, ObjectGrammar
from src.io_utils import schema_string, strict_loads
from src.models import FunctionDefinition, ParameterValue
from src.validation.parameters import validate_parameters

Grammar = ObjectGrammar | ChoiceGrammar
TraceCallback = Callable[[str, bytes, int | None], None]


def inside_json_string(data: bytes) -> bool:
    """Determine whether a JSON prefix ends inside a string."""
    inside = False
    escaped = False

    for byte in data:
        if escaped:
            escaped = False
        elif inside and byte == 92:
            escaped = True
        elif byte == 34:
            inside = not inside

    return inside


class ConstrainedDecoder(BaseModel):
    """Enforce the grammar before appending each model-selected token."""

    max_tokens: int = Field(default=512, ge=1, le=4096)
    max_bytes: int = Field(default=16384, ge=1, le=65536)

    def generate(
        self,
        prompt: str,
        grammar: Grammar,
        client: Any,
        trace: TraceCallback | None = None,
    ) -> object:
        """Generate complete JSON, or fail without returning a partial value.

        Examining logits in descending order and rejecting invalid candidates
        is exactly argmax over a mask with all invalid logits at -infinity.
        It avoids scanning 150,000 tokens when the best token is already valid.
        Forced structural bytes need no model call; their IDs are checked too.
        """
        context = client.encode(prompt)
        output = b""
        consumed = 0
        while consumed < self.max_tokens:
            complete, forced = grammar.inspect(output)
            if complete:
                if trace is not None:
                    trace("complete", output, None)
                return strict_loads(output.decode("utf-8"))
            if forced:
                ids = client.encode(forced.decode("utf-8"))
                if not ids or consumed + len(ids) > self.max_tokens:
                    raise RuntimeError("JSON generation reached token limit")
                pieces = [client.token_bytes.get(index, b"") for index in ids]
                if b"" in pieces or b"".join(pieces) != forced:
                    raise RuntimeError("Tokenizer cannot encode forced syntax")
                for tk_id, piece in zip(ids, pieces):
                    grammar.inspect(output + piece)
                    output += piece
                    if trace is not None:
                        trace("forced", piece, tk_id)
                context = client.encode(prompt + output.decode("utf-8"))
                consumed += len(ids)
            else:
                logits = np.asarray(
                    client.logits_for_next_token(context),
                    dtype=np.float64,
                )
                if logits.ndim != 1 or not np.all(np.isfinite(logits)):
                    raise RuntimeError("Invalid model logits")
                rejected = 0
                inside_string = inside_json_string(output)
                for token_id in np.argsort(-logits, kind="stable"):
                    index = int(token_id)
                    piece = client.token_bytes.get(index)
                    if piece is None:
                        continue
                    if not inside_string and not piece.strip(b" \t\r\n"):
                        continue
                    if len(output) + len(piece) > self.max_bytes:
                        continue
                    try:
                        grammar.inspect(output + piece)
                    except (ValueError, RecursionError):
                        if trace is not None and rejected < 2:
                            trace("rejected", piece, index)
                            rejected += 1
                        continue
                    output += piece
                    context.append(index)
                    consumed += 1
                    if trace is not None:
                        trace("accepted", piece, index)
                    break
                else:
                    raise RuntimeError("No valid token for the JSON schema")
            if len(output) > self.max_bytes:
                raise RuntimeError("Generated JSON exceeds byte limit")
        if grammar.inspect(output)[0]:
            if trace is not None:
                trace("complete", output, None)
            return strict_loads(output.decode("utf-8"))
        raise RuntimeError("JSON generation reached the token limit")


def generate_parameters(
    prompt: str,
    function: FunctionDefinition,
    client: Any,
    trace: TraceCallback | None = None,
) -> dict[str, ParameterValue]:
    """Generate all arguments from the selected schema, without
    extraction rules."""
    from src.llm.prompts import tool_prompt

    context = tool_prompt(prompt, [function])
    context += schema_string(function.name) + ', "arguments":'
    result = ConstrainedDecoder().generate(
        context,
        ObjectGrammar.from_function(function),
        client,
        trace=trace,
    )
    if not isinstance(result, dict):
        raise RuntimeError("Decoder returned a non-object argument value")
    validate_parameters(function, result)
    return result
