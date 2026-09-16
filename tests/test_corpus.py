"""Validate the benchmark's independence, labels and reproducibility."""

from benchmarks.build_corpus import ROOT, build
from benchmarks.run import same_value, schema_valid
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
