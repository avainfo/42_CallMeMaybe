"""Command-line pipeline with one error boundary and atomic output."""

import argparse
from functools import partial
import sys
from pathlib import Path
from time import perf_counter
from typing import Any, Callable, Sequence

from src.decoding.decoder import TraceCallback, generate_parameters
from src.io_utils import load_function_definitions, load_input_prompts
from src.io_utils import write_json
from src.models import FunctionCallResult, FunctionDefinition, ParameterValue
from src.validation.parameters import normalize_parameters, validate_parameters

DEFAULT_FUNCTIONS_PATH = Path("data/input/functions_definition.json")
DEFAULT_INPUT_PATH = Path("data/input/function_calling_tests.json")
DEFAULT_OUTPUT_PATH = Path("data/output/function_calling_results.json")
ClientFactory = Callable[[], Any]
Selector = Callable[..., FunctionDefinition]
Generator = Callable[..., dict[str, ParameterValue]]


def _default_client_factory() -> Any:
    """Import and initialize the SDK only after input validation succeeds."""
    from src.llm.client import LLMClient

    return LLMClient()


def _default_selector(
    prompt: str,
    functions: list[FunctionDefinition],
    client: Any,
    trace: TraceCallback | None = None,
) -> FunctionDefinition:
    """Load the production selector lazily to keep tests model-independent."""
    from src.llm.selector import select_function

    return select_function(prompt, functions, client, trace)


def build_parser() -> argparse.ArgumentParser:
    """Expose the subject's three optional input and output paths."""
    parser = argparse.ArgumentParser(
        description="Generate schema-constrained function calls from requests."
    )
    parser.add_argument(
        "--functions_definition", type=Path, default=DEFAULT_FUNCTIONS_PATH
    )
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT_PATH)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_PATH)
    parser.add_argument(
        "--trace",
        action="store_true",
        help="Displayconstrained decoding events on stderr.",
    )
    parser.add_argument(
        "--profile",
        action="store_true",
        help="Display inference timings and model call counts on stderr.",
    )
    return parser


def _profile_stage(
    index: int,
    phase: str,
    started: float,
    calls_before: int | None,
    tokens_before: int | None,
    client: Any,
) -> None:
    """Report inference duration, forward passes and input tokens."""
    calls_after = getattr(client, "calls", None)
    tokens_after = getattr(client, "processed_input_tokens", None)

    if type(calls_before) is int and type(calls_after) is int:
        calls = str(calls_after - calls_before)
    else:
        calls = "n/a"

    if type(tokens_before) is int and type(tokens_after) is int:
        tokens = str(tokens_after - tokens_before)
    else:
        tokens = "n/a"

    elapsed = perf_counter() - started

    print(
        f"[profile] request={index} phase={phase} "
        f"elapsed={elapsed:.3f}s model_calls={calls} "
        f"input_tokens={tokens}",
        file=sys.stderr,
        flush=True,
    )


def run(
    argv: Sequence[str] | None = None,
    *,
    client_factory: ClientFactory = _default_client_factory,
    selector: Selector = _default_selector,
    generator: Generator = generate_parameters,
) -> int:
    """Validate inputs, generate each call, then publish the complete batch.

    Injectable boundaries let tests exercise errors without loading a model.
    Errors propagate to main; no partial output replaces an existing result.
    """
    arguments = build_parser().parse_args(argv)
    if arguments.trace:
        from src.decoding.trace import print_trace

        selector = partial(selector, trace=print_trace)
        generator = partial(generator, trace=print_trace)
    functions = load_function_definitions(arguments.functions_definition)
    prompts = load_input_prompts(arguments.input)
    if arguments.output.resolve() in {
        arguments.input.resolve(),
        arguments.functions_definition.resolve(),
    }:
        raise RuntimeError("Output path must not overwrite an input file")
    results: list[FunctionCallResult] = []
    client = client_factory() if prompts else None
    for index, prompt in enumerate(prompts, start=1):
        try:
            if arguments.profile:
                started = perf_counter()
                calls_before = getattr(client, "calls", None)
                tokens_before = getattr(client, "processed_input_tokens", None)
            if arguments.trace:
                print(
                    f"[trace] REQUEST {index}/{len(prompts)}: SELECT",
                    file=sys.stderr,
                )
            function = selector(prompt.prompt, functions, client)
            if arguments.profile:
                _profile_stage(
                    index,
                    "select",
                    started,
                    calls_before,
                    tokens_before,
                    client,
                )
            if function not in functions:
                raise RuntimeError("Selected function is not in the catalogue")
            if arguments.profile:
                started = perf_counter()
                calls_before = getattr(client, "calls", None)
                tokens_before = getattr(client, "processed_input_tokens", None)
            if arguments.trace:
                print(
                    f"[trace] REQUEST {index}/{len(prompts)}: "
                    f"ARGUMENTS ({function.name})",
                    file=sys.stderr,
                )
            parameters = generator(prompt.prompt, function, client)
            if arguments.profile:
                _profile_stage(
                    index,
                    "arguments",
                    started,
                    calls_before,
                    tokens_before,
                    client,
                )
            validate_parameters(function, parameters)
            parameters = normalize_parameters(function, parameters)
            results.append(
                FunctionCallResult(
                    prompt=prompt.prompt,
                    name=function.name,
                    parameters=parameters,
                )
            )
        except Exception as error:
            raise RuntimeError(f"Prompt {index}: {error}") from error
    write_json(arguments.output, [result.model_dump() for result in results])
    print(f"Wrote {len(results)} results to {arguments.output}.")
    return 0


def report_error(error: BaseException) -> None:
    """Print a bounded error even when a path or exception contains
    bad Unicode."""
    message = f"Error: {type(error).__name__}: {error}"[:2000]
    encoding = getattr(sys.stderr, "encoding", None) or "utf-8"
    safe = message.encode(encoding, errors="backslashreplace").decode(encoding)
    try:
        print(safe, file=sys.stderr)
    except (OSError, UnicodeError):
        pass


def main() -> None:
    """Turn boundary failures into an error message and nonzero exit status."""
    try:
        status = run()
    except KeyboardInterrupt:
        report_error(RuntimeError("Interrupted by user"))
        status = 130
    except Exception as error:
        report_error(error)
        status = 1
    raise SystemExit(status)
