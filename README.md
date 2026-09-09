_This project has been created as part of the 42 curriculum by ando-sou._

# CallMeMaybe

## Project Overview

CallMeMaybe is a 42 project that converts natural-language prompts into
structured function-call descriptions.

The current implementation is a working V1 pipeline:

1. Load function definitions from JSON.
2. Load user prompts from JSON.
3. Select the most likely function with the provided local LLM SDK.
4. Extract arguments with deterministic V1 Python logic.
5. Validate extracted parameters strictly against the selected function schema.
6. Write the generated calls to a JSON output file.

Function selection uses the LLM. Argument extraction is not full constrained
decoding yet; it is a controlled V1 implementation backed by strict schema
validation.

This implementation uses constrained candidate scoring for function names:
the model is never allowed to freely generate an arbitrary function name for
the final output. Only names loaded from `functions_definition.json` are scored
as candidates, and the selected name must therefore come from the input schema.
The final JSON is assembled by Python code and written with `json.dump`; it is
not generated as free-form text by the LLM.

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
│   ├── arguments/
│   │   └── extractor.py
│   ├── llm/
│   │   ├── client.py
│   │   └── selector.py
│   └── validation/
│       └── parameters.py
└── tests/
    ├── test_extractor.py
    ├── test_io_utils.py
    ├── test_pipeline.py
    └── test_validation.py
```

The provided SDK is isolated in `llm_sdk/`. Project code in `src/` does not
import `torch`, `transformers`, or `huggingface_hub` directly; it uses the
public SDK API through `Small_LLM_Model`.

## Installation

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

## Argument Extraction V1

Argument extraction is currently deterministic V1 Python logic in
`src/arguments/extractor.py`, followed by strict validation against the exact
selected function schema.

The V1 extractor uses the selected function schema where possible:

- `number` parameters are filled from numbers found in the prompt, in schema
  order
- `string` parameters are filled from single-quoted or double-quoted strings,
  in schema order, when present
- a single unquoted `string` parameter falls back to the last useful segment of
  the prompt
- `boolean` parameters recognize common values such as `true`, `false`, `yes`,
  `no`, `enabled`, and `disabled`

It also includes targeted handling for the current sample functions:

- `fn_add_numbers`: extracts numbers in prompt order as `a` and `b`
- `fn_get_square_root`: extracts the first number as `a`
- `fn_greet`: extracts the greeted name
- `fn_reverse_string`: extracts a string between single or double quotes
- `fn_substitute_string_with_regex`: handles the supported regex substitution
  examples for numbers, vowels, and word replacement

This is intentionally limited and should be expanded in later iterations.

## Parameter Validation

After extraction, parameters are validated strictly in
`src/validation/parameters.py`.

Validation checks:

- every expected parameter is present
- no unexpected parameter is present
- `string` parameters are Python `str`
- `number` parameters are Python `int` or `float`, but not `bool`
- `boolean` parameters are Python `bool`

Invalid parameters raise clear `RuntimeError` messages.

This means the final output cannot contain parameter names outside the selected
function schema, and it cannot silently omit required parameters.

## Testing Strategy

The test suite uses `pytest`.

Current coverage includes:

- valid JSON loading
- missing file errors
- invalid JSON errors
- Pydantic validation of function definitions
- numeric argument extraction
- generic schema-ordered number extraction
- single-quoted and double-quoted string extraction
- generic schema-ordered string extraction
- fallback extraction for a single unquoted string parameter
- boolean extraction from common words
- regex argument extraction for numbers, vowels, and word replacement
- strict parameter validation for missing keys, extra keys, and wrong types
- a lightweight integration test for the CLI pipeline

Unit tests and the lightweight integration test do not load the real LLM. The
pipeline integration test injects a fake selector so it can verify file reading,
argument extraction, validation, and output writing quickly and deterministically.

The real LLM path is still exercised manually by running:

```bash
make
```

## Known Limitations

- Argument extraction is V1 deterministic logic, not general natural-language
  argument parsing.
- The project does not yet implement full constrained decoding.
- Parameter extraction is validated after the fact; it is not produced by a
  token-level constrained decoder.
- The lightweight integration test does not validate real LLM selection
  quality.
- Runtime depends on local model loading and can be slow.
- Hugging Face may warn about unauthenticated requests if no `HF_TOKEN` is set.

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
