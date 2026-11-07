"""Independent syntax, Unicode, schema and adversarial token-mask checks."""

import json
from typing import Any

import numpy as np
import pytest
from pydantic import BaseModel

from src.decoding.decoder import ConstrainedDecoder
from src.decoding.grammar import ChoiceGrammar, ObjectGrammar
from src.decoding.trace import format_trace_event, print_trace
from src.io_utils import strict_loads
from src.models import FunctionDefinition, ScalarType, ValueDefinition
from tests.fakes import ScriptedClient


def function(kind: ScalarType = "string") -> FunctionDefinition:
    """Build an arbitrary function unrelated to demonstration names."""
    return FunctionDefinition(
        name="unseen_operation",
        description="Independent test function",
        parameters={"value": ValueDefinition(type=kind)},
        returns=ValueDefinition(type="null"),
    )


@pytest.mark.parametrize(
    "kind,value",
    [
        ("number", b"0"),
        ("number", b"-0.25"),
        ("number", b"1e+3"),
        ("number", b"-2.5E-3"),
        ("integer", b"-42"),
        ("boolean", b"true"),
        ("boolean", b"false"),
        ("null", b"null"),
        ("string", b'""'),
        ("string", b'"a\\n\\t\\b\\f\\r\\/b"'),
        ("string", b'"say \\"hello\\""'),
        ("string", '"café 東京 😀"'.encode()),
        ("string", b'"\\ud83d\\ude00"'),
    ],
)
def test_every_byte_prefix_and_constrained_generation(
    kind: ScalarType,
    value: bytes,
) -> None:
    """Accept every prefix and reconstruct exact values through
    masked logits."""
    grammar = ObjectGrammar.from_function(function(kind))
    target = b'{"value":' + value + b"}"
    for index in range(len(target)):
        assert not grammar.inspect(target[:index])[0]
    assert grammar.inspect(target)[0]
    # A byte-script cannot count escaped quotes, so don't boost bad tokens
    # inside a string in this test; malformed masks get dedicated cases.
    client = ScriptedClient(targets=[target])
    client.token_bytes = {i: bytes([i]) for i in range(256)}
    result = ConstrainedDecoder().generate("TEST", grammar, client)
    assert result == strict_loads(target.decode())


@pytest.mark.parametrize(
    "kind,value",
    [
        ("number", b"NaN"),
        ("number", b"Infinity"),
        ("number", b"-Infinity"),
        ("number", b"01"),
        ("number", b"+1"),
        ("number", b".5"),
        ("number", b"1."),
        ("number", b"1e"),
        ("number", b"1e+"),
        ("number", b"1e999"),
        ("number", b"true"),
        ("integer", b"1.5"),
        ("boolean", b"0"),
        ("boolean", b'"false"'),
        ("null", b"false"),
        ("string", b'"\\q"'),
        ("string", b'"\\uZZZZ"'),
        ("string", b'"\n"'),
        ("string", b'"\\ud800"'),
        ("string", b'"\\udc00"'),
        ("string", b'"\\ud800\\u0041"'),
        ("string", b'"\xff"'),
        ("string", b'"\xed\xa0\x80"'),
        ("string", b'"\xc0\xaf"'),
    ],
)
def test_invalid_json_and_wrong_types_are_never_allowed(
    kind: ScalarType,
    value: bytes,
) -> None:
    """Reject invalid scalars before they can complete an output object."""
    grammar = ObjectGrammar.from_function(function(kind))
    with pytest.raises(ValueError):
        grammar.inspect(b'{"value": ' + value + b"}")


@pytest.mark.parametrize(
    "data",
    [
        b"{}",
        b'{"wrong": 1}',
        b'{"value": 1, "extra": 2}',
        b'{"value": 1, "value": 2}',
        b'{"value": 1,}',
        b'{"value": 1} prose',
    ],
)
def test_exact_object_keys_and_termination(data: bytes) -> None:
    """Reject omissions, duplicates, extras, trailing commas and prose."""
    with pytest.raises(ValueError):
        ObjectGrammar.from_function(function("number")).inspect(data)


def test_invalid_highest_logits_are_masked() -> None:
    """Reject high-scoring NaN, malformed UTF-8, special IDs and
    trailing text."""
    target = b'{"value":-2.5e+3}'
    result = ConstrainedDecoder().generate(
        "TEST",
        ObjectGrammar.from_function(function("number")),
        ScriptedClient(targets=[target]),
    )
    assert result == {"value": -2500.0}


def test_token_can_span_fields() -> None:
    """Check every byte of a token crossing string, punctuation and boolean."""
    fn = FunctionDefinition(
        name="new",
        description="Test",
        parameters={
            "x": ValueDefinition(type="string"),
            "y": ValueDefinition(type="boolean"),
        },
        returns=ValueDefinition(type="null"),
    )
    grammar = ObjectGrammar.from_function(fn)
    assert grammar.inspect(b'{"x": "yes", "y": false}')[0]
    with pytest.raises(ValueError):
        grammar.inspect(b'{"x": "yes", "y": "false"}')


def test_choice_names_share_prefix_and_contain_unicode() -> None:
    """Only exact catalogue entries can complete the selection grammar."""
    names = ["op", "operation", 'café"']
    grammar = ChoiceGrammar(choices=[json.dumps(n).encode() for n in names])
    for name in names:
        target = json.dumps(name).encode()
        client = ScriptedClient(targets=[target])
        client.token_bytes = {i: bytes([i]) for i in range(256)}
        assert ConstrainedDecoder().generate("TEST", grammar, client) == name
    with pytest.raises(ValueError):
        grammar.inspect(b'"op_other"')


def test_limits_and_empty_objects() -> None:
    """Stop nonterminating output and allow zero-argument functions."""
    grammar = ObjectGrammar.from_function(function())
    with pytest.raises(RuntimeError, match="token limit"):
        ConstrainedDecoder(max_tokens=2).generate(
            "TEST",
            grammar,
            ScriptedClient(targets=[b'{"value": "long"}']),
        )
    fn = function().model_copy(update={"parameters": {}})
    assert (
        ConstrainedDecoder().generate(
            "TEST",
            ObjectGrammar.from_function(fn),
            ScriptedClient(targets=[b"{}"]),
        )
        == {}
    )


def test_missing_legal_token_is_an_error() -> None:
    """Fail closed when no available token can continue the schema."""

    class NoTokenClient(BaseModel):
        """Return an unusable vocabulary after initial tokenization."""

        token_bytes: dict[int, bytes] = {0: b"garbage"}

        def encode(self, text: str) -> list[int]:
            """Produce an empty context for this deliberately broken client."""
            return []

        def logits_for_next_token(self, ids: list[int]) -> np.ndarray:
            """Return a finite score for the only invalid candidate."""
            return np.array([1.0])

    with pytest.raises(RuntimeError, match="No valid token"):
        ConstrainedDecoder().generate(
            "TEST",
            ChoiceGrammar(choices=[b'"a"', b"true"]),
            NoTokenClient(),
        )


def test_decoder_trace_callback() -> None:
    """Observe generation without changing the decoded result."""
    events: list[tuple[str, bytes, int | None]] = []

    def record(
        kind: str,
        data: bytes,
        token_id: int | None,
    ) -> None:
        events.append((kind, data, token_id))

    grammar = ObjectGrammar.from_function(function("boolean"))
    client = ScriptedClient(targets=[b'{"value":true}'])

    result = ConstrainedDecoder().generate(
        "TEST",
        grammar,
        client,
        trace=record,
    )

    assert result == {"value": True}

    kinds = [kind for kind, _, _ in events]

    assert "forced" in kinds
    assert "accepted" in kinds
    assert kinds[-1] == "complete"
    assert events[-1][1] == b'{"value":true}'


def test_trace_format_preserves_raw_bytes() -> None:
    """Display partial UTF-8 tokens without decoding errors."""
    result = format_trace_event("accepted", b"\xf0\x9f", 42)

    assert "ACCEPTED" in result
    assert "token=42" in result
    assert r"\xf0\x9f" in result


def test_trace_output_uses_stderr(capsys: Any) -> None:
    """Keep tracing separate from the normal program output."""
    print_trace("forced", b'{"count":', 123)

    captured = capsys.readouterr()

    assert captured.out == ""
    assert "[trace] FORCED" in captured.err
    assert "token=123" in captured.err
    assert "count" in captured.err


def test_trace_reports_rejected_candidates() -> None:
    """Report rejected model tokens without changing generation."""
    events: list[tuple[str, bytes, int | None]] = []

    def record(
        kind: str,
        data: bytes,
        token_id: int | None,
    ) -> None:
        events.append((kind, data, token_id))

    grammar = ObjectGrammar.from_function(function("boolean"))
    client = ScriptedClient(targets=[b'{"value":true}'])

    result = ConstrainedDecoder().generate(
        "TEST",
        grammar,
        client,
        trace=record,
    )

    assert result == {"value": True}

    rejected = [event for event in events if event[0] == "rejected"]
    assert rejected
    assert any(event[0] == "accepted" for event in events)
    assert events[-1][0] == "complete"
