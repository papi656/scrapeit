"""Pure scoring functions for the extraction eval.

Correctness is field-level exact match after normalisation. Expected values of
`null` mean the field must stay absent -- filling it counts as a hallucination.
Fields not mentioned in a case's expected mapping are ignored.
"""

from __future__ import annotations

import math
import statistics
import unicodedata
from dataclasses import asdict, dataclass, field
from typing import Any

from scrapeit.datamodel import DataModel

FATAL_ERROR_MARKERS = (
    "extract call failed",
    "unparseable JSON",
    "expected an object",
)


def is_empty(value: Any) -> bool:
    return value is None or value == "" or value == [] or value == {}


def normalize_string(value: str) -> str:
    text = unicodedata.normalize("NFKC", str(value))
    text = " ".join(text.split()).strip()
    while len(text) >= 2 and text[0] == text[-1] and text[0] in "\"'`":
        text = text[1:-1].strip()
    return text.rstrip(".").casefold()


def values_equal(expected: Any, actual: Any) -> bool:
    if expected is None or expected == "" or expected == [] or expected == {}:
        return is_empty(actual)
    if isinstance(expected, list):
        if not isinstance(actual, list):
            return False
        expected_set = sorted(normalize_string(v) for v in expected)
        actual_set = sorted(normalize_string(v) for v in actual)
        return expected_set == actual_set
    if isinstance(expected, bool):
        return isinstance(actual, bool) and actual is expected
    if isinstance(expected, (int, float)) and not isinstance(expected, bool):
        return (
            isinstance(actual, (int, float))
            and not isinstance(actual, bool)
            and float(actual) == float(expected)
        )
    if isinstance(expected, str):
        return isinstance(actual, str) and normalize_string(actual) == normalize_string(expected)
    return expected == actual


@dataclass
class FieldScore:
    field: str
    expected: Any
    actual: Any
    correct: bool


@dataclass
class CaseScore:
    id: str
    passed: bool
    expect_no_row: bool
    fields: list[FieldScore] = field(default_factory=list)
    required_present: int = 0
    required_total: int = 0
    hallucinated: int = 0
    hallucination_opportunities: int = 0
    fatal_error: bool = False

    @property
    def field_correct(self) -> int:
        return sum(1 for f in self.fields if f.correct)

    @property
    def field_total(self) -> int:
        return len(self.fields)


def _has_fatal_error(errors: list[str]) -> bool:
    return any(any(marker in err for marker in FATAL_ERROR_MARKERS) for err in errors)


def score_case(
    case: Any,
    rows: list[dict[str, Any]],
    model: DataModel,
    *,
    errors: list[str] | None = None,
) -> CaseScore:
    errors = errors or []
    fatal_error = _has_fatal_error(errors)

    if case.expect_no_row:
        return CaseScore(
            id=case.id,
            passed=(not rows and not fatal_error),
            expect_no_row=True,
            fatal_error=fatal_error,
        )

    row = rows[0] if len(rows) == 1 else {}
    field_scores: list[FieldScore] = []
    hallucinated = 0
    hallucination_opportunities = 0

    for name, expected in case.expected.items():
        actual = row.get(name)
        correct = values_equal(expected, actual)
        field_scores.append(FieldScore(name, expected, actual, correct))
        if expected is None:
            hallucination_opportunities += 1
            if not is_empty(actual):
                hallucinated += 1

    required_fields = [f.name for f in model.fields if f.required]
    required_present = sum(1 for name in required_fields if not is_empty(row.get(name)))
    required_total = len(required_fields)

    passed = (
        not fatal_error
        and len(rows) == 1
        and all(f.correct for f in field_scores)
        and required_present == required_total
    )
    return CaseScore(
        id=case.id,
        passed=passed,
        expect_no_row=False,
        fields=field_scores,
        required_present=required_present,
        required_total=required_total,
        hallucinated=hallucinated,
        hallucination_opportunities=hallucination_opportunities,
        fatal_error=fatal_error,
    )


def _percentile(values: list[float], pct: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    index = max(0, min(len(ordered) - 1, math.ceil(pct / 100.0 * len(ordered)) - 1))
    return ordered[index]


def _ratio(numerator: int, denominator: int) -> float | None:
    return numerator / denominator if denominator else None


@dataclass
class Metrics:
    cases: int
    passed_cases: int
    case_pass_rate: float | None
    field_correct: int
    field_total: int
    field_accuracy: float | None
    required_present: int
    required_total: int
    required_field_pass_rate: float | None
    hallucinated_fields: int
    hallucination_opportunities: int
    hallucination_rate: float | None
    mean_latency_ms: float | None
    p50_latency_ms: float | None
    p95_latency_ms: float | None
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    estimated_cost_usd: float | None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def summarize(
    case_scores: list[CaseScore],
    latencies: list[float],
    *,
    prompt_tokens: int = 0,
    completion_tokens: int = 0,
    total_tokens: int = 0,
    price_in: float | None = None,
    price_out: float | None = None,
) -> Metrics:
    passed = sum(1 for s in case_scores if s.passed)
    field_correct = sum(s.field_correct for s in case_scores)
    field_total = sum(s.field_total for s in case_scores)
    required_present = sum(s.required_present for s in case_scores)
    required_total = sum(s.required_total for s in case_scores)
    hallucinated = sum(s.hallucinated for s in case_scores)
    opportunities = sum(s.hallucination_opportunities for s in case_scores)

    cost: float | None = None
    if price_in is not None and price_out is not None:
        cost = prompt_tokens * price_in / 1_000_000 + completion_tokens * price_out / 1_000_000

    return Metrics(
        cases=len(case_scores),
        passed_cases=passed,
        case_pass_rate=_ratio(passed, len(case_scores)),
        field_correct=field_correct,
        field_total=field_total,
        field_accuracy=_ratio(field_correct, field_total),
        required_present=required_present,
        required_total=required_total,
        required_field_pass_rate=_ratio(required_present, required_total),
        hallucinated_fields=hallucinated,
        hallucination_opportunities=opportunities,
        hallucination_rate=_ratio(hallucinated, opportunities),
        mean_latency_ms=(sum(latencies) / len(latencies)) if latencies else None,
        p50_latency_ms=(statistics.median(latencies) if latencies else None),
        p95_latency_ms=_percentile(latencies, 95),
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        total_tokens=total_tokens,
        estimated_cost_usd=cost,
    )
