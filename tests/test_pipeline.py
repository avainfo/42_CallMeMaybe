"""Production selection and argument decoding tested with scripted logits."""

import json
from pathlib import Path

from src.cli import run
from tests.fakes import ScriptedClient


def test_pipeline_uses_decoder_with_new_functions(tmp_path: Path) -> None:
    """Run the real production path with novel names and controlled
    model IDs."""
    definitions = [{
        "name": "arbitrary_difference", "description": "Subtract b from a",
        "parameters": {"a": {"type": "number"}, "b": {"type": "number"}},
        "returns": {"type": "number"},
    }, {
        "name": "other_action", "description": "Copy a string",
        "parameters": {"text": {"type": "string"}},
        "returns": {"type": "string"},
    }]
    functions = tmp_path / "functions.json"
    prompts = tmp_path / "prompts.json"
    output = tmp_path / "output.json"
    functions.write_text(json.dumps(definitions))
    prompts.write_text(json.dumps([{"prompt": "Subtract b=2 from a=10"}]))
    client = ScriptedClient(targets=[
        b'"arbitrary_difference"', b'{"a":10,"b":2}',
    ])
    assert run([
        "--functions_definition", str(functions), "--input", str(prompts),
        "--output", str(output),
    ], client_factory=lambda: client) == 0
    assert json.loads(output.read_text()) == [{
        "prompt": "Subtract b=2 from a=10", "name": "arbitrary_difference",
        "parameters": {"a": 10, "b": 2},
    }]
