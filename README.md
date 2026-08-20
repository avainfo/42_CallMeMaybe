*This project has been created as part of the 42 curriculum by avainfo.*

# CallMeMaybe

## Description

CallMeMaybe will translate natural-language prompts into structured function
calls using the subject-provided `llm_sdk`. Phase 1 currently provides only
the project environment, CLI, input models, and JSON validation. It performs
no model inference and writes no result file.

## Instructions

Install dependencies and validate the supplied inputs:

```bash
uv sync
uv run python -m src
```

On a 42 workstation, the optional helper keeps large development files in
`~/sgoinfre/callmemaybe`:

```bash
. scripts/use_sgoinfre.sh
uv sync
```

Run `make lint` for the mandatory flake8 and mypy checks. Use
`uv run python -m src --help` to see the available input and output paths.

## Project status

Only Phase 1 is implemented. The constrained-decoding algorithm, model
generation, function selection, argument extraction, performance analysis,
and complete testing strategy will be documented when they actually exist.

## Resources and AI usage

The subject-provided SDK and the Pydantic documentation are the current
technical foundations. AI assistance was used to review and implement the
Phase 1 project scaffolding; every change is intended to remain explainable
and reviewable by the author.
