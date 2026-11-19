"""Validate the benchmark's independence, labels and reproducibility."""

import math
from typing import Any

import pytest

from benchmarks.build_corpus import ROOT, build
from benchmarks.run import (
    assess_report,
    functional_match_on_source,
    same_value,
    schema_valid,
)
from types import SimpleNamespace
from benchmarks import run as benchmark_run
from src.io_utils import read_json


def test_corpus_is_reproducible_and_schema_valid() -> None:
    """Check all 160 labelled fixtures without evaluating or loading
    the LLM."""
    definitions, cases = build()
    assert definitions == read_json(ROOT / "functions.json")
    assert cases == read_json(ROOT / "cases.json")
    assert len(cases) == 160
    assert len({case["id"] for case in cases}) == 160
    assert len({case["prompt"] for case in cases}) == 160
    assert len({case["category"] for case in cases}) == 10
    assert all(schema_valid(case["expected"], definitions) for case in cases)
    assert not any(fn["name"].startswith("fn_") for fn in definitions)


def test_comparison_distinguishes_booleans_and_numbers() -> None:
    """Avoid claiming semantic success through Python's True == 1 behavior."""
    assert not same_value(True, 1)
    assert not same_value(0, False)
    assert same_value(1e3, 1000)
    assert not same_value(float("inf"), 1)
    assert not same_value({"a": 1, "extra": 0}, {"a": 1})


@pytest.mark.parametrize(
    "actual,expected",
    [
        (0.0, 1e-13),
        (1.0, math.nextafter(1.0, 2.0)),
        (float(2**53), 2**53 + 1),
        (1e12 + 0.5, 1e12),
        (float("inf"), float("inf")),
        (float("nan"), float("nan")),
    ],
)
def test_numeric_comparison_has_no_tolerance(
    actual: float,
    expected: int | float,
) -> None:
    """Reject tiny differences, rounded large integers and nonfinite values."""
    assert not same_value(actual, expected)
    assert not same_value({"value": actual}, {"value": expected})


@pytest.mark.parametrize(
    "elapsed,complete,passed",
    [
        (299.999, True, True),
        (300.0, True, False),
        (300.001, True, False),
        (1.0, False, False),
    ],
)
def test_performance_requires_complete_batch_under_five_minutes(
    elapsed: float,
    complete: bool,
    passed: bool,
) -> None:
    """Enforce strict timing at the boundary and reject partial checkpoints."""
    report: dict[str, Any] = {
        "completed": 10 if complete else 9,
        "requested": 10,
        "corpus_size": 160,
        "exact_correct": 9,
        "schema_valid": 10,
    }
    assess_report(report, elapsed)
    assert report["performance_passed"] is passed
    assert report["passed"] is passed
    assert not report["full_corpus_complete"]


def test_regex_functional_match_on_source() -> None:
    """Accept matching effects without claiming regex equivalence."""
    expected: dict[str, Any] = {
        "name": "regex_replace",
        "parameters": {
            "source": "Room 40, floor 1",
            "pattern": r"\d+",
            "replacement": "X",
        },
    }
    actual: dict[str, Any] = {
        "name": "regex_replace",
        "parameters": {
            "source": "Room 40, floor 1",
            "pattern": r"[0-9]+",
            "replacement": "X",
        },
    }

    assert not same_value(actual, expected)
    assert functional_match_on_source(actual, expected)

    unicode_expected = {
        **expected,
        "parameters": {
            **expected["parameters"],
            "source": "Room ٤٠, floor １",
        },
    }
    unicode_actual = {
        **actual,
        "parameters": {
            **actual["parameters"],
            "source": "Room ٤٠, floor １",
        },
    }

    assert not functional_match_on_source(unicode_actual, unicode_expected)


def test_evaluate_case_profiles_both_phases(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Track phase calls, including when argument generation fails."""

    class FakeClient:
        calls = 0

    client = FakeClient()
    monkeypatch.setattr(benchmark_run, "_CLIENT", client)

    def fake_select(*_args: Any) -> SimpleNamespace:
        client.calls += 3
        return SimpleNamespace(name="echo")

    def fake_generate(*_args: Any) -> dict[str, str]:
        client.calls += 5
        return {"text": "hello"}

    monkeypatch.setattr(benchmark_run, "select_function", fake_select)
    monkeypatch.setattr(benchmark_run, "generate_parameters", fake_generate)
    monkeypatch.setattr(benchmark_run, "schema_valid", lambda *_args: True)

    case: dict[str, Any] = {
        "id": "profile-test",
        "prompt": "Say hello",
        "expected": {
            "name": "echo",
            "parameters": {"text": "hello"},
        },
    }

    result = benchmark_run.evaluate_case(case, [], None)

    assert result["exact_correct"]
    assert result["functional_correct"]
    assert result["selection_model_calls"] == 3
    assert result["arguments_model_calls"] == 5
    assert result["model_calls"] == 8
    assert result["selection_seconds"] >= 0
    assert result["arguments_seconds"] >= 0

    def failing_generate(*_args: Any) -> dict[str, str]:
        client.calls += 2
        raise RuntimeError("forced failure")

    monkeypatch.setattr(benchmark_run, "generate_parameters", failing_generate)

    failed = benchmark_run.evaluate_case(case, [], None)

    assert failed["error"] == "forced failure"
    assert not failed["exact_correct"]
    assert not failed["functional_correct"]
    assert failed["selection_model_calls"] == 3
    assert failed["arguments_model_calls"] == 2
    assert failed["model_calls"] == 5
    assert failed["arguments_seconds"] >= 0
