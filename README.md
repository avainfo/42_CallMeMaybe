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

`make` loads the local model, then generates function names and arguments
with constrained decoding. CPU inference can be slow.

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

## Function selection approach

The selector uses `ConstrainedDecoder` with `ChoiceGrammar`. The LLM sees the full catalogue and the request, while the grammar permits only JSON strings encoding names present in `functions_definition.json`. It therefore remains an LLM decision, but an invalid or unknown function name cannot be emitted. The selector does not use keyword routing or example-specific branches.

## Parameter generation

Production never imports or calls the former regex extractor. After the LLM chooses a catalogue function, the constrained decoder generates the complete argument object from the parameter names and scalar types in that definition. The decoder validates every token prefix, so missing keys, extra keys, wrong scalar types, invalid escapes, nonfinite numbers, and trailing prose cannot complete.

## Parameter validation

Pydantic validates the input catalogue and output model. The independent validator checks exact parameter names, declared scalar types, finite numbers, and UTF-8-safe values before atomic serialization.

## Design decisions

The decoder operates on the original bytes represented by the tokenizer because a ByteLevel token may contain punctuation, several JSON characters, or part of a UTF-8 sequence. The grammar is compiled from the selected Pydantic schema and keeps required keys in definition order, which makes the state finite and reviewable. Structural bytes are forced when there is one legal continuation; otherwise the model's highest-scoring token is selected after invalid tokens have been masked. The SDK remains untouched and production code uses only its public API.

## Performance analysis

The project targets 100% schema-valid JSON outputs, at least 90%
function-calling accuracy, and a batch execution time below 300 seconds.

The production pipeline uses Qwen3-0.6B with constrained decoding.
Every model forward pass processes the full input context because the
provided SDK does not expose KV-cache reuse.

### CPU optimization

The default number of CPU inference threads was increased from four
to eight after benchmarking the same 11 requests on the development
workstation.

| Configuration |   Elapsed time |
| ------------- | -------------: |
| 4 CPU threads | 266.70 seconds |
| 8 CPU threads | 168.49 seconds |

This represents a 36.8% reduction in wall-clock execution time.
Both configurations produced identical JSON output files.

These results were measured on the development workstation with model
files already cached. They do not guarantee equivalent performance
on other machines, including the 42 evaluation hardware.

The thread count can be overridden before starting Python:

```bash
OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 uv run python -m src
```

### Inference profiling

The optional `--profile` flag reports execution time, model forward
passes, and cumulative input tokens for each pipeline stage:

```bash
uv run python -m src --profile
```

Profiling output is written to stderr and does not change the
generated JSON file.

The baseline 11-request run required 129 model forward passes.
This metric helps identify expensive requests and distinguish
function-selection costs from argument-generation costs.

### Constrained decoding trace

The optional `--trace` flag displays token-level decoding decisions:

```bash
uv run python -m src --trace
```

Trace events include accepted tokens, rejected candidates, forced
syntax tokens, and completed JSON values. The trace is written to
stderr and is intended for debugging and demonstration.

## Challenges faced

Qwen ByteLevel tokens can combine punctuation, several fields, or a partial UTF-8 scalar. Prefix validation therefore accepts incomplete but potentially valid numbers and strings while rejecting invalid escapes, control characters, unpaired surrogates, nonfinite numbers, wrong types, duplicate keys, and trailing text. The I/O boundary applies the same discipline to hostile files and model failures and publishes output only after the whole batch succeeds.

## Testing strategy

`make test` runs 98 fast tests without loading Qwen. They cover every scalar type, signed decimal and scientific number prefixes, Unicode and escaped strings, hostile tokens, wrong schemas, duplicate keys, non-UTF-8 files, atomic output failures, exact benchmark numeric comparisons, the strict five-minute boundary, and a pipeline test with a scripted token-level client. `benchmarks/cases.json` is a separate 160-case oracle corpus; its expected answers are generated from fixed operands and never inferred by production code. The benchmark is the separate real-model check.

## Resources

- [RFC 8259](https://www.rfc-editor.org/rfc/rfc8259), the JSON grammar.
- [Python JSON documentation](https://docs.python.org/3/library/json.html).
- [Pydantic validation documentation](https://docs.pydantic.dev/latest/).
- [Qwen3-0.6B model card](https://huggingface.co/Qwen/Qwen3-0.6B).

AI tools were used during design and review of the constrained decoder, adversarial test design, debugging, and documentation.

## Known limitations

- The grammar currently supports scalar arguments (`string`, `number`, `integer`, `boolean`, and `null`); nested arrays and objects are rejected at schema loading time.
- Runtime depends on local model loading and can be slow on CPU.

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
