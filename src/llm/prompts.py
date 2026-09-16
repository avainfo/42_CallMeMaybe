"""Qwen's public tool-call chat framing, without a template dependency."""

import json

from src.models import FunctionDefinition


def tool_prompt(request: str, functions: list[FunctionDefinition]) -> str:
    """Describe tools using standard object schemas and open a tool call."""
    tools = []
    for function in functions:
        tools.append({"type": "function", "function": {
            "name": function.name, "description": function.description,
            "parameters": {
                "type": "object", "properties": {
                    name: value.model_dump(exclude_defaults=True)
                    for name, value in function.parameters.items()
                },
                "required": list(function.parameters),
                "additionalProperties": False,
            },
        }})
    signatures = "\n".join(
        json.dumps(tool, ensure_ascii=False) for tool in tools
    )
    signatures = signatures.replace("<|", "\\u003c|")
    if "<|" in request:
        encoded = json.dumps(request, ensure_ascii=False)
        request = "Request encoded as a JSON string: " + encoded.replace(
            "<|", "\\u003c|",
        )
    return (
        "<|im_start|>system\n"
        "You are a precise function-calling assistant. "
        "Extract arguments from the request; do not execute the function. "
        "Preserve strings exactly. Respect negation and parameter roles. "
        "Use parameter names as semantic guidance: a source or source_string "
        "is the complete original text; regex or pattern is the matching "
        "expression; replacement is replacement text. Keep regexes concise "
        "and do not add capturing parentheses unless requested. Infer the "
        "matching expression from the natural-language request.\n\n"
        "# Tools\n\nYou may call one or more functions to assist with the "
        "user query.\n\nYou are provided with function signatures within "
        "<tools></tools> XML tags:\n<tools>\n"
        + signatures
        + "\n</tools>\n\nFor each function call, return a json object with "
        "function name and arguments within <tool_call></tool_call> "
        'XML tags:\n<tool_call>\n{"name": <function-name>, '
        '"arguments": <args-json-object>}'
        "\n</tool_call><|im_end|>\n"
        f"<|im_start|>user\n{request}<|im_end|>\n"
        "<|im_start|>assistant\n<think>\n\n</think>\n\n"
        '<tool_call>\n{"name":'
    )
