_This project has been created as part of the 42 curriculum by ando-sou._

# CallMeMaybe

## Description

CallMeMaybe is a 42 project that converts natural-language prompts into
structured function-call descriptions.

The production pipeline loads a function catalogue and requests, lets the LLM choose one catalogue entry, then generates its complete argument object with a generic token-level JSON grammar. Every generated token must preserve the exact schema, scalar type, finite-number rules, and valid UTF-8 string rules.

The output is serialized strictly and atomically. Malformed input, hostile Unicode, model errors, and invalid generated values are reported as `Error: ...` with a nonzero status.

## Repository Structure

```text
.
├── Makefile
├── pyproject.toml
├── mypy.ini
├── .flake8
├── data/
│   ├── input/
│   │   ├── functions_definition.json
│   │   └── function_calling_tests.json
│   └── output/
│       └── function_calling_results.json
├── llm_sdk/
│   └── llm_sdk/
│       └── __init__.py
├── src/
│   ├── __main__.py
│   ├── cli.py
│   ├── io_utils.py
│   ├── models.py
│   ├── decoding/
│   │   ├── grammar.py
│   │   └── decoder.py
│   ├── llm/
│   │   ├── client.py
│   │   └── selector.py
│   └── validation/
│       └── parameters.py
└── tests/
    ├── test_io_utils.py
    ├── test_pipeline.py
    └── test_validation.py
```

The provided SDK is isolated in `llm_sdk/`. Project code in `src/` does not
import `torch`, `transformers`, or `huggingface_hub` directly; it uses the
public SDK API through `Small_LLM_Model`.

## Instructions

Install the project dependencies with:

```bash
make install
```

This runs:

```bash
uv sync
```

The project uses `uv` and the local workspace package `llm-sdk`.

## Usage

Run the pipeline with:

```bash
make
```

or explicitly:

```bash
make run
```

Both launch:

```bash
uv run python -m src
```

By default, the program reads:

```text
data/input/functions_definition.json
data/input/function_calling_tests.json
```

and writes:

```text
data/output/function_calling_results.json
```

Custom paths are available:

```bash
uv run python -m src \
  --functions_definition path/to/functions_definition.json \
  --input path/to/function_calling_tests.json \
  --output path/to/function_calling_results.json
```

`make` can be slow because the local model is loaded before scoring function
names.

## Input Files

### `functions_definition.json`

This file is a JSON array of available functions. Each function contains:

- `name`: function name
- `description`: natural-language description
- `parameters`: object mapping parameter names to their types
- `returns`: return type description

Example:

```json
{
  "name": "fn_add_numbers",
  "description": "Add two numbers together and return their sum.",
  "parameters": {
    "a": {
      "type": "number"
    },
    "b": {
      "type": "number"
    }
  },
  "returns": {
    "type": "number"
  }
}
```

### `function_calling_tests.json`

This file is a JSON array of user prompts:

```json
{
  "prompt": "What is the sum of 2 and 3?"
}
```

Both input files are validated with Pydantic models before the pipeline runs.

## Output Format

The output file is a JSON array. Each item contains exactly:

- `prompt`
- `name`
- `parameters`

Example:

```json
{
  "prompt": "What is the sum of 2 and 3?",
  "name": "fn_add_numbers",
  "parameters": {
    "a": 2,
    "b": 3
  }
}
```

## Function Selection Approach

Function selection is performed with the provided SDK.

The project wrapper in `src/llm/client.py` loads `Small_LLM_Model`, encodes
text, calls `get_logits_from_input_ids`, converts logits to NumPy arrays, and
scores candidate continuations with mean log-probabilities.

For each user prompt, `src/llm/selector.py` builds an internal prompt listing
all available functions and their descriptions. It then scores each valid
function name from `functions_definition.json` as a possible continuation and
selects the highest-scoring candidate.

This restricts the function-name output space to valid schema names while
keeping selection LLM-based instead of replacing it with global keyword
heuristics. As a result, no function outside the schema can be produced by the
selector.

## Parameter generation

Production never imports or calls the former regex extractor. After the LLM chooses a catalogue function, the constrained decoder generates the complete argument object from the parameter names and scalar types in that definition. The decoder validates every token prefix, so missing keys, extra keys, wrong scalar types, invalid escapes, nonfinite numbers, and trailing prose cannot complete.

## Parameter validation

Pydantic validates the input catalogue and output model. The independent validator checks exact parameter names, declared scalar types, finite numbers, and UTF-8-safe values before atomic serialization.

## Testing strategy

`make test` runs 88 fast tests. They cover every scalar type, signed decimal and scientific number prefixes, Unicode and escaped strings, hostile tokens, wrong schemas, duplicate keys, non-UTF-8 files, atomic output failures, and a pipeline test with a scripted token-level client. `benchmarks/cases.json` is a separate 160-case oracle corpus; its expected answers are generated from fixed operands and are never inferred by production code.

## Resources

- [RFC 8259](https://www.rfc-editor.org/rfc/rfc8259), the JSON grammar.
- [Python JSON documentation](https://docs.python.org/3/library/json.html).
- [Pydantic validation documentation](https://docs.pydantic.dev/latest/).
- [Qwen3-0.6B model card](https://huggingface.co/Qwen/Qwen3-0.6B).

AI assistance was used to inspect the subject, design and review the grammar, write adversarial tests, and document the implementation. The final decoder, error handling, and benchmark are local code that can be explained and tested at peer evaluation.

## Known limitations

- The grammar currently supports scalar arguments (`string`, `number`, `integer`, `boolean`, and `null`); nested arrays and objects are rejected at schema loading time.
- Runtime depends on local model loading and can be slow on CPU.

## AI Usage

AI assistance was used to help inspect, implement, test, and document this V1
pipeline. The implementation remains reviewable: the SDK stays isolated,
production function selection uses the provided LLM SDK, deterministic V1
argument extraction is explicit in project code, and behavior is covered by
unit and lightweight integration tests.

## Commands Summary

```bash
make install
```

Install or synchronize dependencies with `uv sync`.

```bash
make
```

Run the pipeline. This is the default target.

```bash
make run
```

Run the pipeline explicitly.

```bash
make lint
```

Run `flake8 .`, then `mypy` with the project options.

```bash
make test
```

Run the pytest suite.

```bash
make clean
```

Remove Python caches, lint/test caches, and generated output.
