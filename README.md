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

The target is at least 90% exact function-and-argument accuracy, 100% schema-valid
results, and strictly less than 300 seconds for the evaluated batch. Numeric
comparisons use equality without absolute or relative tolerance; booleans are
not numbers. Numerically equal JSON values such as `1000` and `1e3` compare
equal, while different parsed numeric values do not.

Run the independent 160-case corpus with:

```bash
uv run python -m benchmarks.run --workers 4 \
  --output data/output/benchmark-independent.json
```

Each report contains predictions, expected calls, schema and exact-match counts,
wall time, model forward-pass counts, platform details, and source hashes.
Elapsed time includes model loading, generation, progress-report writes, and
worker shutdown; it excludes initial imports/input validation and the final
report write. `performance_passed` requires a complete batch in less than 300
seconds. The command exits nonzero if timing, accuracy, or schema validity
fails. It continues past five minutes to finish measuring accuracy.

`--limit` and `--start` select a subset. A passing subset does not certify all
160 cases: check `full_corpus_complete`. Four workers load four model instances;
this measures the parallel benchmark, whereas the normal CLI is sequential.

The official 11-prompt run on 2026-09-16 used Qwen/Qwen3-0.6B on CPU with cached
model files, after removing the example-specific regex hints. GNU `time -v`
around `make run` measured **173.78 seconds** and **5,200,392 KiB peak RSS
(4.96 GiB)**. All 11 outputs had valid schemas and correct function names.
Nine exactly matched the canonical expected arguments. The other two generated
`([0-9]+)` and `([aeiouAEIOU])`; applying these to their supplied strings gave
the expected replacements. Thus all 11 supplied examples behaved correctly,
but only **9/11 were exact argument matches**. This does not prove general
regex equivalence or accuracy on unseen inputs.

The tested working tree is based on commit
`34e900e894640519844eb9ad213c66f916a58fb8` plus the prompt and benchmark changes.
The tested `src/llm/prompts.py` SHA-256 is
`81be533cdca4ddb5f65592cbe55acd744046b8a1c3ae966eafbcb1b28478a2cc`.
Local evidence is in `data/output/official-report.json`,
`data/output/official-provenance.json`, and `data/output/official-time.txt`.
Reports contain source fingerprints; generated output remains ignored by Git
and is removed by `make clean`.

## Challenges faced

Qwen ByteLevel tokens can combine punctuation, several fields, or a partial UTF-8 scalar. Prefix validation therefore accepts incomplete but potentially valid numbers and strings while rejecting invalid escapes, control characters, unpaired surrogates, nonfinite numbers, wrong types, duplicate keys, and trailing text. The I/O boundary applies the same discipline to hostile files and model failures and publishes output only after the whole batch succeeds.

## Testing strategy

`make test` runs 98 fast tests without loading Qwen. They cover every scalar type, signed decimal and scientific number prefixes, Unicode and escaped strings, hostile tokens, wrong schemas, duplicate keys, non-UTF-8 files, atomic output failures, exact benchmark numeric comparisons, the strict five-minute boundary, and a pipeline test with a scripted token-level client. `benchmarks/cases.json` is a separate 160-case oracle corpus; its expected answers are generated from fixed operands and never inferred by production code. The benchmark is the separate real-model check.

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

AI assistance was used to inspect the subject, review the grammar, write adversarial tests, and document the implementation. The SDK remains isolated, the decoder is local and explainable, and the benchmark records the evidence needed for peer review.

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
