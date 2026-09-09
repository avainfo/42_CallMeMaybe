"""Light integration test for the CLI pipeline without loading the real LLM."""

import json
from pathlib import Path
from typing import Any

from src.cli import run
from src.models import FunctionDefinition


def _write_json(path: Path, data: object) -> None:
    path.write_text(json.dumps(data), encoding="utf-8")


def test_pipeline_writes_expected_json_without_real_llm(
    tmp_path: Path,
) -> None:
    functions_path = tmp_path / "functions_definition.json"
    prompts_path = tmp_path / "function_calling_tests.json"
    output_path = tmp_path / "function_calling_results.json"

    _write_json(
        functions_path,
        [
            {
                "name": "fn_add_numbers",
                "description": "Add two numbers together.",
                "parameters": {
                    "a": {"type": "number"},
                    "b": {"type": "number"},
                },
                "returns": {"type": "number"},
            },
            {
                "name": "fn_reverse_string",
                "description": "Reverse a string.",
                "parameters": {"s": {"type": "string"}},
                "returns": {"type": "string"},
            },
        ],
    )
    _write_json(
        prompts_path,
        [
            {"prompt": "What is the sum of 2 and 3?"},
            {"prompt": "Reverse the string \"hello\""},
        ],
    )

    def fake_client_factory() -> object:
        return object()

    def fake_selector(
        prompt: str,
        functions: list[FunctionDefinition],
        client: Any,
    ) -> FunctionDefinition:
        del client
        name = (
            "fn_add_numbers"
            if "sum" in prompt
            else "fn_reverse_string"
        )
        return next(
            function for function in functions if function.name == name
        )

    status = run(
        [
            "--functions_definition",
            str(functions_path),
            "--input",
            str(prompts_path),
            "--output",
            str(output_path),
        ],
        client_factory=fake_client_factory,
        selector=fake_selector,
    )

    assert status == 0
    assert output_path.exists()

    raw_output = json.loads(output_path.read_text(encoding="utf-8"))
    assert isinstance(raw_output, list)
    assert raw_output == [
        {
            "prompt": "What is the sum of 2 and 3?",
            "name": "fn_add_numbers",
            "parameters": {"a": 2, "b": 3},
        },
        {
            "prompt": "Reverse the string \"hello\"",
            "name": "fn_reverse_string",
            "parameters": {"s": "hello"},
        },
    ]
    for item in raw_output:
        assert set(item.keys()) == {"prompt", "name", "parameters"}
