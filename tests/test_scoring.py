from types import SimpleNamespace

import pytest

from evals.scoring import (
    CaseScore,
    FieldScore,
    is_empty,
    normalize_string,
    score_case,
    summarize,
    values_equal,
)
from scrapeit.datamodel import DataModel, Field


def model():
    return DataModel(
        "interview_question",
        "Question.",
        [
            Field("question", "string", required=True),
            Field("company", "string"),
            Field("role_level", "enum", values=["intern", "mid", "senior"]),
            Field("topics", "list", of="string"),
        ],
    )


def case(case_id="c", expected=None, expect_no_row=False):
    return SimpleNamespace(
        id=case_id,
        expected=expected if expected is not None else {},
        expect_no_row=expect_no_row,
    )


def test_normalize_string():
    assert normalize_string("  Design a   Cache. ") == "design a cache"
    assert normalize_string('"Quoted"') == "quoted"
    assert normalize_string("ﬁle") == "file"


def test_is_empty():
    assert is_empty(None)
    assert is_empty("")
    assert is_empty([])
    assert is_empty({})
    assert not is_empty(0)
    assert not is_empty(False)
    assert not is_empty(["x"])


def test_values_equal_strings_normalized():
    assert values_equal("Design a cache.", "design a   cache")
    assert not values_equal("Design a cache", "Design a queue")


def test_values_equal_lists_order_insensitive():
    assert values_equal(["A", "b"], ["b", "a"])
    assert not values_equal(["a", "b"], ["a"])
    assert not values_equal(["a"], "a")


def test_values_equal_null_requires_absence():
    assert values_equal(None, None)
    assert values_equal(None, "")
    assert values_equal(None, [])
    assert not values_equal(None, "unknown")


def test_values_equal_bool_and_numbers():
    assert values_equal(True, True)
    assert not values_equal(True, 1)
    assert values_equal(3, 3.0)
    assert not values_equal(3, "3")


def test_score_case_pass():
    c = case("ok", {"question": "Design a cache.", "company": "Acme", "role_level": None})
    score = score_case(c, [{"question": "design a cache", "company": "ACME"}], model())
    assert score.passed is True
    assert score.field_correct == 3
    assert score.field_total == 3
    assert score.required_present == 1
    assert score.required_total == 1
    assert score.hallucinated == 0
    assert score.hallucination_opportunities == 1
    assert all(f.correct for f in score.fields)


def test_score_case_hallucinated_null_field_fails():
    c = case("halluc", {"question": "Q", "company": None, "role_level": None})
    score = score_case(c, [{"question": "Q", "company": "Invented"}], model())
    assert score.passed is False
    assert score.hallucinated == 1
    assert score.hallucination_opportunities == 2


def test_score_case_missing_required_fails():
    c = case("missing", {"question": "Q"})
    score = score_case(c, [{"company": "Acme"}], model())
    assert score.passed is False
    assert score.required_present == 0
    assert score.required_total == 1


def test_score_case_fatal_error_fails():
    c = case("err", {"question": "Q"})
    score = score_case(c, [], model(), errors=["item 0: extract returned unparseable JSON (boom)"])
    assert score.passed is False
    assert score.fatal_error is True


def test_score_case_validation_error_alone_does_not_mark_fatal():
    c = case("val", {"question": "Q"})
    score = score_case(c, [{"question": "Q"}], model(), errors=["item 0: required field 'x' is missing"])
    assert score.fatal_error is False
    assert score.passed is True


def test_score_case_multiple_rows_fails():
    c = case("multi", {"question": "Q"})
    score = score_case(c, [{"question": "Q"}, {"question": "Q"}], model())
    assert score.passed is False


def test_score_case_expect_no_row():
    c = case("empty", expect_no_row=True)
    pass_score = score_case(c, [], model())
    assert pass_score.passed is True
    fail_score = score_case(c, [{"question": "Invented"}], model())
    assert fail_score.passed is False
    fatal_score = score_case(c, [], model(), errors=["item 0: extract call failed: offline"])
    assert fatal_score.passed is False


def test_summarize_metrics_and_cost():
    good = case("good", {"question": "Q", "company": "Acme"})
    bad = case("bad", {"question": "Q", "company": None})
    scores = [
        score_case(good, [{"question": "Q", "company": "Acme"}], model()),
        score_case(bad, [{"question": "Q", "company": "Wrong"}], model()),
    ]
    metrics = summarize(
        scores,
        [10.0, 20.0, 30.0],
        prompt_tokens=1_000_000,
        completion_tokens=500_000,
        total_tokens=1_500_000,
        price_in=2.0,
        price_out=4.0,
    ).to_dict()
    assert metrics["cases"] == 2
    assert metrics["passed_cases"] == 1
    assert metrics["case_pass_rate"] == 0.5
    assert metrics["field_correct"] == 3
    assert metrics["field_total"] == 4
    assert metrics["field_accuracy"] == 0.75
    assert metrics["required_present"] == 2
    assert metrics["required_total"] == 2
    assert metrics["hallucinated_fields"] == 1
    assert metrics["hallucination_opportunities"] == 1
    assert metrics["hallucination_rate"] == 1.0
    assert metrics["mean_latency_ms"] == 20.0
    assert metrics["p50_latency_ms"] == 20.0
    assert metrics["p95_latency_ms"] == 30.0
    assert metrics["estimated_cost_usd"] == pytest.approx(4.0)


def test_summarize_empty_optional_metrics():
    metrics = summarize([], []).to_dict()
    assert metrics["cases"] == 0
    assert metrics["case_pass_rate"] is None
    assert metrics["field_accuracy"] is None
    assert metrics["hallucination_rate"] is None
    assert metrics["mean_latency_ms"] is None
    assert metrics["estimated_cost_usd"] is None
