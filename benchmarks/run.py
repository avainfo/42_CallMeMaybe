"""Measure real-model accuracy using independent labels and predictions."""

import argparse
import hashlib
import math
import multiprocessing
import os
import platform
import re
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Iterator

from src.cli import report_error
from src.decoding.decoder import generate_parameters
from src.io_utils import load_function_definitions, read_json, write_json
from src.llm.client import LLMClient
from src.llm.selector import select_function
from src.models import FunctionDefinition

ROOT = Path(__file__).parent
_CLIENT: LLMClient | None = None
_LOAD_SECONDS = 0.0


def same_value(actual: Any, expected: Any) -> bool:
    """Compare values independently, keeping bool distinct from numbers."""
    if isinstance(expected, bool) or expected is None:
        return actual is expected
    if isinstance(expected, (int, float)):
        return (
            type(actual) in (int, float)
            and (not isinstance(actual, float) or math.isfinite(actual))
            and actual == expected
        )
    if isinstance(expected, dict):
        return (
            isinstance(actual, dict)
            and actual.keys() == expected.keys()
            and all(
                same_value(actual[key], value)
                for key, value in expected.items()
            )
        )
    return type(actual) is type(expected) and actual == expected


def functional_match_on_source(
    actual: dict[str, Any],
    expected: dict[str, Any],
) -> bool:
    """Compare regex behavior on the tested source, not globally."""
    if same_value(actual, expected):
        return True

    if actual.get("name") != expected.get("name"):
        return False

    if expected.get("name") != "regex_replace":
        return False

    got = actual.get("parameters")
    want = expected.get("parameters")

    if not isinstance(got, dict) or not isinstance(want, dict):
        return False

    keys = {"source", "pattern", "replacement"}
    if set(got) != keys or set(want) != keys:
        return False

    if any(
        not isinstance(value, str) for value in (*got.values(), *want.values())
    ):
        return False

    if got["source"] != want["source"]:
        return False

    if got["replacement"] != want["replacement"]:
        return False

    try:
        expected_result = re.sub(
            want["pattern"], want["replacement"], want["source"]
        )
        actual_result = re.sub(
            got["pattern"], got["replacement"], got["source"]
        )
    except re.error:
        return False

    return actual_result == expected_result


def schema_valid(actual: dict[str, Any], definitions: Any) -> bool:
    """Check raw schemas without using production parameter validators."""
    if set(actual) != {"name", "parameters"}:
        return False
    matches = [d for d in definitions if d["name"] == actual["name"]]
    if len(matches) != 1:
        return False
    schema = matches[0]["parameters"]
    params = actual["parameters"]
    if not isinstance(params, dict) or set(params) != set(schema):
        return False
    types = {
        "string": (str,),
        "number": (int, float),
        "integer": (int,),
        "boolean": (bool,),
        "null": (type(None),),
    }
    return all(
        type(params[key]) in types[value["type"]]
        and (not isinstance(params[key], float) or math.isfinite(params[key]))
        for key, value in schema.items()
    )


def initialize_worker() -> None:
    """Load one SDK model per process, with no model inherited across fork."""
    global _CLIENT, _LOAD_SECONDS
    started = time.perf_counter()
    _CLIENT = LLMClient()
    _LOAD_SECONDS = time.perf_counter() - started


def evaluate_case(
    case: dict[str, Any],
    functions: list[FunctionDefinition],
    raw: Any,
) -> dict[str, Any]:
    """Record prediction accuracy, phase timings and model calls."""
    if _CLIENT is None:
        raise RuntimeError("Benchmark worker is not initialized")

    entry: dict[str, Any] = dict(case)
    before = time.perf_counter()
    calls = _CLIENT.calls

    entry.update(
        selection_seconds=0.0,
        arguments_seconds=0.0,
        selection_model_calls=0,
        arguments_model_calls=0,
    )

    try:
        selection_start = time.perf_counter()
        selection_calls_before = _CLIENT.calls

        try:
            function = select_function(case["prompt"], functions, _CLIENT)
        finally:
            entry["selection_seconds"] = time.perf_counter() - selection_start
            entry["selection_model_calls"] = (
                _CLIENT.calls - selection_calls_before
            )

        arguments_start = time.perf_counter()
        arguments_calls_before = _CLIENT.calls

        try:
            parameters = generate_parameters(case["prompt"], function, _CLIENT)
        finally:
            entry["arguments_seconds"] = time.perf_counter() - arguments_start
            entry["arguments_model_calls"] = (
                _CLIENT.calls - arguments_calls_before
            )

        actual = {"name": function.name, "parameters": parameters}

        entry.update(
            actual=actual,
            schema_valid=schema_valid(actual, raw),
            function_correct=function.name == case["expected"]["name"],
            exact_correct=same_value(actual, case["expected"]),
            functional_correct=functional_match_on_source(
                actual, case["expected"]
            ),
        )

    except Exception as error:
        entry.update(
            error=str(error),
            schema_valid=False,
            function_correct=False,
            exact_correct=False,
            functional_correct=False,
        )

    entry.update(
        seconds=time.perf_counter() - before,
        model_calls=_CLIENT.calls - calls,
        worker_pid=os.getpid(),
        load_seconds=_LOAD_SECONDS,
    )

    return entry


def predictions(
    cases: list[Any],
    functions: list[FunctionDefinition],
    raw: Any,
    workers: int,
) -> Iterator[dict[str, Any]]:
    """Evaluate serially or in explicitly requested CPU processes."""
    if workers == 1:
        initialize_worker()
        for case in cases:
            yield evaluate_case(case, functions, raw)
        return
    with ProcessPoolExecutor(
        max_workers=workers,
        initializer=initialize_worker,
        mp_context=multiprocessing.get_context("spawn"),
    ) as pool:
        tasks = [
            pool.submit(evaluate_case, case, functions, raw) for case in cases
        ]
        for task in as_completed(tasks):
            yield task.result()


def source_hashes() -> dict[str, str]:
    """Fingerprint the implementation and fixed corpus used for this run."""
    project = ROOT.parent
    paths = sorted((project / "src").rglob("*.py"))
    paths += [ROOT / "functions.json", ROOT / "cases.json", Path(__file__)]
    return {
        str(path.relative_to(project)): hashlib.sha256(
            path.read_bytes()
        ).hexdigest()
        for path in paths
    }


def assess_report(report: dict[str, Any], elapsed: float) -> None:
    """Assess the selected batch, including loading and worker shutdown.

    Partial checkpoints cannot pass. A subset can pass its own criteria
    without certifying the full independent corpus.
    """
    complete = report["completed"] == report["requested"]
    report.update(
        elapsed_seconds=elapsed,
        time_limit_seconds=300,
        timing_scope="model loading through batch completion and shutdown",
        batch_complete=complete,
        full_corpus_complete=(
            complete and report["requested"] == report["corpus_size"]
        ),
        performance_passed=complete and elapsed < 300,
        accuracy_passed=(
            complete and report["exact_correct"] / report["requested"] >= 0.9
        ),
        schema_passed=(
            complete and report["schema_valid"] == report["requested"]
        ),
    )
    report["passed"] = all(
        report[key]
        for key in (
            "performance_passed",
            "accuracy_passed",
            "schema_passed",
        )
    )


def run() -> int:
    """Fail unless the batch has valid schemas, 90% accuracy and <300 s."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--workers", type=int, choices=range(1, 9), default=1)
    parser.add_argument(
        "--output", type=Path, default=Path("data/output/benchmark.json")
    )
    args = parser.parse_args()
    cases = read_json(ROOT / "cases.json")
    if not isinstance(cases, list):
        raise RuntimeError("Benchmark cases must be a list")
    if args.start < 0 or args.start >= len(cases) or args.limit < 0:
        raise RuntimeError("Invalid benchmark start or limit")
    selected = cases[args.start:]
    if args.limit:
        selected = selected[: args.limit]
    functions = load_function_definitions(ROOT / "functions.json")
    raw = read_json(ROOT / "functions.json")
    hashes = source_hashes()
    started = time.perf_counter()
    results = []
    report: dict[str, Any] = {}
    for entry in predictions(selected, functions, raw, args.workers):
        results.append(entry)
        report = {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "model": "Qwen/Qwen3-0.6B",
            "device": "cpu",
            "workers": args.workers,
            "omp_threads": os.environ.get("OMP_NUM_THREADS", "4"),
            "elapsed_seconds": time.perf_counter() - started,
            "model_calls": sum(row["model_calls"] for row in results),
            "completed": len(results),
            "requested": len(selected),
            "corpus_size": len(cases),
            "source_sha256": hashes,
            "schema_valid": sum(row["schema_valid"] for row in results),
            "function_correct": sum(
                row["function_correct"] for row in results
            ),
            "exact_correct": sum(row["exact_correct"] for row in results),
            "functional_correct": sum(
                row["functional_correct"] for row in results
            ),
            "results": results,
        }
        assess_report(report, time.perf_counter() - started)
        write_json(args.output, report)
        print(
            f"{len(results)}/{len(selected)} {entry['id']}: "
            f"exact={entry['exact_correct']} ({entry['seconds']:.2f}s)",
            flush=True,
        )
    assess_report(report, time.perf_counter() - started)
    write_json(args.output, report)
    print(
        f"Report: {args.output} (passed={report['passed']}, "
        f"elapsed={report['elapsed_seconds']:.2f}s)"
    )
    return 0 if report["passed"] else 1


def main() -> None:
    """Exit cleanly if the model or benchmark files are unavailable."""
    try:
        status = run()
    except KeyboardInterrupt:
        report_error(RuntimeError("Benchmark interrupted"))
        status = 130
    except Exception as error:
        report_error(error)
        status = 1
    raise SystemExit(status)


if __name__ == "__main__":
    main()
