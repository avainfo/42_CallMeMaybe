"""Production selection and argument decoding tested with scripted logits."""

import json
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace
from typing import Any

import pytest

from src.cli import run, _profile_stage
from src.models import FunctionDefinition, ParameterValue
from tests.fakes import ScriptedClient


@pytest.mark.parametrize("trace_enabled", [False, True])
def test_pipeline_uses_decoder_with_new_functions(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    trace_enabled: bool,
) -> None:
    """Run the real production path with novel names and controlled
    model IDs."""
    definitions = [
        {
            "name": "arbitrary_difference",
            "description": "Subtract b from a",
            "parameters": {"a": {"type": "number"}, "b": {"type": "number"}},
            "returns": {"type": "number"},
        },
        {
            "name": "other_action",
            "description": "Copy a string",
            "parameters": {"text": {"type": "string"}},
            "returns": {"type": "string"},
        },
    ]
    functions = tmp_path / "functions.json"
    prompts = tmp_path / "prompts.json"
    output = tmp_path / "output.json"
    functions.write_text(json.dumps(definitions))
    prompts.write_text(json.dumps([{"prompt": "Subtract b=2 from a=10"}]))
    client = ScriptedClient(
        targets=[
            b'"arbitrary_difference"',
            b'{"a":10,"b":2}',
        ]
    )
    args = [
        "--functions_definition",
        str(functions),
        "--input",
        str(prompts),
        "--output",
        str(output),
    ]
    if trace_enabled:
        args.append("--trace")

    assert (
        run(
            args,
            client_factory=lambda: client,
        )
        == 0
    )
    assert json.loads(output.read_text()) == [
        {
            "prompt": "Subtract b=2 from a=10",
            "name": "arbitrary_difference",
            "parameters": {"a": 10, "b": 2},
        }
    ]

    captured = capsys.readouterr()

    if trace_enabled:
        assert "[trace] REQUEST 1/1: SELECT" in captured.err
        assert (
            "[trace] REQUEST 1/1: ARGUMENTS (arbitrary_difference)"
        ) in captured.err
        assert captured.err.count("[trace] COMPLETE") == 2
    else:
        assert captured.err == ""


def test_profile_stage_reports_token_count(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Report per-stage deltas rather than cumulative counters."""
    client = SimpleNamespace(
        calls=6,
        processed_input_tokens=1200,
    )

    _profile_stage(
        index=1,
        phase="select",
        started=perf_counter(),
        calls_before=4,
        tokens_before=900,
        client=client,
    )

    captured = capsys.readouterr()

    assert captured.out == ""
    assert "phase=select" in captured.err
    assert "model_calls=2" in captured.err
    assert "input_tokens=300" in captured.err


def test_profile_isolates_pipeline_stage_counters(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Count model calls and tokens separately for each stage."""
    definitions = tmp_path / "functions.json"
    inputs = tmp_path / "inputs.json"
    output = tmp_path / "output.json"

    definitions.write_text(
        json.dumps(
            [
                {
                    "name": "echo_text",
                    "description": "Copy a text value.",
                    "parameters": {
                        "text": {"type": "string"},
                    },
                    "returns": {"type": "string"},
                }
            ]
        )
    )
    inputs.write_text(json.dumps([{"prompt": "Copy hello"}]))

    client = SimpleNamespace(
        calls=0,
        processed_input_tokens=0,
    )

    def select(
        prompt: str,
        functions: list[FunctionDefinition],
        client: Any,
    ) -> FunctionDefinition:
        """Simulate function selection inference."""
        client.calls += 2
        client.processed_input_tokens += 100
        return functions[0]

    def generate(
        prompt: str,
        function: FunctionDefinition,
        client: Any,
    ) -> dict[str, ParameterValue]:
        """Simulate argument generation inference."""
        client.calls += 3
        client.processed_input_tokens += 250
        return {"text": "hello"}

    status = run(
        [
            "--functions_definition",
            str(definitions),
            "--input",
            str(inputs),
            "--output",
            str(output),
            "--profile",
        ],
        client_factory=lambda: client,
        selector=select,
        generator=generate,
    )

    assert status == 0

    lines = [
        line
        for line in capsys.readouterr().err.splitlines()
        if line.startswith("[profile]")
    ]

    assert len(lines) == 2

    assert "phase=select" in lines[0]
    assert "model_calls=2" in lines[0]
    assert "input_tokens=100" in lines[0]

    assert "phase=arguments" in lines[1]
    assert "model_calls=3" in lines[1]
    assert "input_tokens=250" in lines[1]

    results = json.loads(output.read_text())
    assert results[0]["parameters"] == {"text": "hello"}
