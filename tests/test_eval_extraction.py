import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from conftest import fake_response, llm_cfg
from evals import extraction as eval_mod
from evals.dataset import EvalDataError, file_sha256, load_cases
from evals.extraction import (
    EvalError,
    compare_metrics,
    regression_reasons,
    run_eval,
)
from scrapeit.datamodel import DataModel, Field


@pytest.fixture(autouse=True)
def _no_extract_sleep(monkeypatch):
    monkeypatch.setattr("scrapeit.extract.time.sleep", lambda seconds: None)


def model():
    return DataModel(
        "interview_question",
        "Question.",
        [
            Field("question", "string", required=True),
            Field("company", "string"),
            Field("role_level", "enum", values=["intern", "mid", "senior"]),
        ],
    )


def write_jsonl(path: Path, entries: list[dict]):
    path.write_text("\n".join(json.dumps(e) for e in entries) + "\n")
    return path


def entries():
    return [
        {
            "id": "a",
            "item": {"title": "T", "url": "https://example.com/a", "body": "Question: Q"},
            "expected": {"question": "Q", "company": "Acme", "role_level": None},
        },
        {
            "id": "b",
            "item": {"title": "T2", "url": "https://example.com/b", "body": "nothing"},
            "expected": {},
            "expect_no_row": True,
        },
    ]


def fixture():
    return {
        "version": 1,
        "model": "recorded-model",
        "cases": {
            "a": {
                "content": json.dumps({"question": "Q", "company": "Acme"}),
                "prompt_tokens": 100,
                "completion_tokens": 20,
                "total_tokens": 120,
                "latency_ms": 10.0,
            },
            "b": {
                "content": "{}",
                "prompt_tokens": 50,
                "completion_tokens": 10,
                "total_tokens": 60,
                "latency_ms": 20.0,
            },
        },
    }


def test_load_cases_valid(tmp_path):
    p = write_jsonl(tmp_path / "cases.jsonl", entries())
    cases = load_cases(p)
    assert [c.id for c in cases] == ["a", "b"]
    assert cases[0].item.url == "https://example.com/a"
    assert cases[1].expect_no_row is True


@pytest.mark.parametrize(
    ("entry", "fragment"),
    [
        ({"item": {"title": "T", "url": "u"}}, "'id' must be a non-empty string"),
        ({"id": "x", "item": {"title": "T"}}, "item is missing 'url'"),
        ({"id": "x", "item": {"title": "T", "url": "u", "bogus": 1}}, "unknown item fields"),
        (
            {"id": "x", "item": {"title": "T", "url": "u"}, "expected": {"a": None}, "expect_no_row": True},
            "expect_no_row cases must have an empty 'expected'",
        ),
    ],
)
def test_load_cases_rejects_malformed_entry(tmp_path, entry, fragment):
    p = write_jsonl(tmp_path / "cases.jsonl", [entry])
    with pytest.raises(EvalDataError, match=fragment):
        load_cases(p)


def test_load_cases_rejects_duplicate_ids(tmp_path):
    p = write_jsonl(
        tmp_path / "cases.jsonl",
        [
            {"id": "x", "item": {"title": "T", "url": "u"}, "expected": {}},
            {"id": "x", "item": {"title": "T", "url": "u"}, "expected": {}},
        ],
    )
    with pytest.raises(EvalDataError, match="duplicate case id 'x'"):
        load_cases(p)


def test_load_cases_rejects_bad_json_and_empty(tmp_path):
    p = tmp_path / "cases.jsonl"
    p.write_text("{not json}\n")
    with pytest.raises(EvalDataError, match="invalid JSON"):
        load_cases(p)
    p.write_text("\n")
    with pytest.raises(EvalDataError, match="empty"):
        load_cases(p)
    with pytest.raises(EvalDataError, match="not found"):
        load_cases(tmp_path / "missing.jsonl")


def test_file_sha256(tmp_path):
    p = tmp_path / "f"
    p.write_bytes(b"abc")
    assert file_sha256(p) == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"


def test_run_eval_replay(tmp_path):
    cases = load_cases(write_jsonl(tmp_path / "cases.jsonl", entries()))
    cfg = llm_cfg("extract", model="recorded-model")
    reports, metrics, recorded = run_eval(
        cases,
        model(),
        cfg,
        mode="replay",
        fixture=fixture(),
        price_in=1.0,
        price_out=2.0,
    )
    assert [r["id"] for r in reports] == ["a", "b"]
    assert [r["passed"] for r in reports] == [True, True]
    assert recorded == {}
    assert metrics["cases"] == 2
    assert metrics["passed_cases"] == 2
    assert metrics["case_pass_rate"] == 1.0
    assert metrics["field_accuracy"] == 1.0
    assert metrics["hallucination_rate"] == 0.0
    assert metrics["prompt_tokens"] == 150
    assert metrics["completion_tokens"] == 30
    assert metrics["total_tokens"] == 180
    assert metrics["mean_latency_ms"] == 15.0
    assert metrics["estimated_cost_usd"] == pytest.approx(150 / 1e6 + 60 / 1e6)


def test_run_eval_replay_missing_fixture_case(tmp_path):
    cases = load_cases(write_jsonl(tmp_path / "cases.jsonl", entries()))
    broken = fixture()
    broken["cases"].pop("a")
    with pytest.raises(EvalError, match="no recorded response for case 'a'"):
        run_eval(cases, model(), llm_cfg("extract"), mode="replay", fixture=broken)


def test_run_eval_replay_recorded_error_is_scored_as_failure(tmp_path):
    cases = load_cases(write_jsonl(tmp_path / "cases.jsonl", entries()))
    broken = fixture()
    broken["cases"]["a"] = {"error": "RuntimeError: offline", "latency_ms": 5.0}
    reports, metrics, _ = run_eval(cases, model(), llm_cfg("extract"), mode="replay", fixture=broken)
    assert reports[0]["passed"] is False
    assert "extract call failed" in reports[0]["errors"][0]
    assert metrics["passed_cases"] == 1


def test_run_eval_record_captures_fixture_and_metrics(tmp_path):
    cases = load_cases(write_jsonl(tmp_path / "cases.jsonl", entries()))
    inner = SimpleNamespace(
        chat=SimpleNamespace(
            completions=SimpleNamespace(
                create=lambda **kwargs: None,
            )
        )
    )

    # Build a real fake client with scripted responses (conftest FakeClient).
    from conftest import FakeClient

    client = FakeClient(
        [
            fake_response(
                json.dumps({"question": "Q", "company": "Acme"}),
                prompt_tokens=100,
                completion_tokens=20,
                total_tokens=120,
            ),
            fake_response("{}", prompt_tokens=50, completion_tokens=10, total_tokens=60),
        ]
    )
    reports, metrics, recorded = run_eval(
        cases,
        model(),
        llm_cfg("extract", model="live-model"),
        mode="record",
        inner_client=client,
    )
    assert [r["passed"] for r in reports] == [True, True]
    assert set(recorded) == {"a", "b"}
    assert recorded["a"]["content"] == json.dumps({"question": "Q", "company": "Acme"})
    assert recorded["a"]["prompt_tokens"] == 100
    assert recorded["a"]["completion_tokens"] == 20
    assert recorded["a"]["total_tokens"] == 120
    assert recorded["a"]["latency_ms"] >= 0
    assert metrics["prompt_tokens"] == 150
    assert metrics["total_tokens"] == 180
    assert metrics["estimated_cost_usd"] is None


def test_compare_metrics_and_regressions():
    baseline = {
        "case_pass_rate": 1.0,
        "field_accuracy": 1.0,
        "required_field_pass_rate": 1.0,
        "hallucination_rate": 0.0,
        "mean_latency_ms": 10.0,
        "prompt_tokens": 100,
        "completion_tokens": 20,
        "total_tokens": 120,
        "estimated_cost_usd": 0.01,
    }
    current = dict(baseline)
    current["field_accuracy"] = 0.5
    current["total_tokens"] = 200
    current["estimated_cost_usd"] = 0.02
    lines = compare_metrics(baseline, current)
    assert any("field_accuracy" in line and "-0.5000" in line for line in lines)
    reasons = regression_reasons(baseline, current)
    assert any("field_accuracy dropped" in r for r in reasons)
    assert any("total_tokens increased" in r for r in reasons)
    assert regression_reasons(baseline, baseline) == []


def test_cli_replay_writes_result_and_baseline(tmp_path, capsys):
    dataset = write_jsonl(tmp_path / "cases.jsonl", entries())
    fixtures = tmp_path / "fixtures.json"
    fixtures.write_text(json.dumps(fixture()))
    baseline = tmp_path / "baseline.json"
    results = tmp_path / "results"

    code = eval_mod.main(
        [
            "--mode",
            "replay",
            "--dataset",
            str(dataset),
            "--fixtures",
            str(fixtures),
            "--baseline",
            str(baseline),
            "--results-dir",
            str(results),
            "--write-baseline",
        ]
    )
    assert code == 0
    assert baseline.exists()
    assert len(list(results.glob("*.json"))) == 1
    out = capsys.readouterr().out
    assert "wrote baseline:" in out
    assert "extraction eval [replay] model=recorded-model" in out


def test_cli_fail_on_regression(tmp_path):
    dataset = write_jsonl(tmp_path / "cases.jsonl", entries())
    fixtures = tmp_path / "fixtures.json"
    fixtures.write_text(json.dumps(fixture()))
    baseline = tmp_path / "baseline.json"
    baseline.write_text(
        json.dumps(
            {
                "metrics": {
                    "case_pass_rate": 1.0,
                    "field_accuracy": 1.0,
                    "required_field_pass_rate": 1.0,
                    "hallucination_rate": 0.0,
                    "total_tokens": 1,
                    "estimated_cost_usd": 0.0,
                }
            }
        )
    )
    code = eval_mod.main(
        [
            "--mode",
            "replay",
            "--dataset",
            str(dataset),
            "--fixtures",
            str(fixtures),
            "--baseline",
            str(baseline),
            "--results-dir",
            str(tmp_path / "results"),
            "--fail-on-regression",
        ]
    )
    assert code == 1


def test_cli_invalid_dataset_returns_2(tmp_path, capsys):
    code = eval_mod.main(
        [
            "--mode",
            "replay",
            "--dataset",
            str(tmp_path / "missing.jsonl"),
            "--results-dir",
            str(tmp_path / "results"),
        ]
    )
    assert code == 2
    assert "error:" in capsys.readouterr().err


def test_checked_in_replay_matches_baseline():
    from scrapeit.config import LLMConfig
    from scrapeit.datamodel import load_data_model

    cases = load_cases(eval_mod.DEFAULT_DATASET)
    model = load_data_model(eval_mod.DEFAULT_DATA_MODEL)
    fixture = eval_mod._load_fixture(eval_mod.DEFAULT_FIXTURES)
    baseline = json.loads(eval_mod.DEFAULT_BASELINE.read_text())
    pricing = baseline["pricing"]
    cfg = LLMConfig("extract", "replay://", "replay", fixture["model"])
    _, metrics, _ = run_eval(
        cases,
        model,
        cfg,
        mode="replay",
        fixture=fixture,
        price_in=pricing["prompt_per_million_usd"],
        price_out=pricing["completion_per_million_usd"],
    )
    assert metrics == baseline["metrics"]


def test_run_eval_replay_supports_multiple_recorded_calls(tmp_path):
    cases = load_cases(write_jsonl(tmp_path / "cases.jsonl", entries()))
    multi = fixture()
    multi["cases"]["a"] = {
        "calls": [
            {"error": "RuntimeError: transient", "latency_ms": 5.0},
            {
                "content": json.dumps({"question": "Q", "company": "Acme"}),
                "prompt_tokens": 100,
                "completion_tokens": 20,
                "total_tokens": 120,
                "latency_ms": 7.0,
            },
        ]
    }
    reports, metrics, _ = run_eval(cases, model(), llm_cfg("extract"), mode="replay", fixture=multi)
    assert reports[0]["passed"] is True
    assert reports[0]["errors"] == []
    assert reports[0]["prompt_tokens"] == 100
    assert reports[0]["latency_ms"] == 12.0
