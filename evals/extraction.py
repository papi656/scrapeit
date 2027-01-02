"""Extraction eval: correctness, latency, tokens, and optional cost.

Modes:
  replay  -- deterministic; reads recorded responses from the fixture file.
  live    -- calls the configured extraction LLM (LLM_EXTRACT_*).
  record  -- live, and overwrites the fixture file with the responses.

Run from the repo root:
    uv run python -m evals.extraction --mode replay
    uv run python -m evals.extraction --mode live
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from dotenv import load_dotenv

from scrapeit import extract as extract_module
from scrapeit.config import LLMConfig, llm_config
from scrapeit.datamodel import DataModel, load_data_model

from .dataset import EvalCase, file_sha256, load_cases
from .scoring import CaseScore, score_case, summarize

EVAL_DIR = Path(__file__).resolve().parent
REPO_ROOT = EVAL_DIR.parent
DEFAULT_DATASET = EVAL_DIR / "data" / "extraction.jsonl"
DEFAULT_DATA_MODEL = REPO_ROOT / "data_model.yaml"
DEFAULT_FIXTURES = EVAL_DIR / "fixtures" / "extraction_responses.json"
DEFAULT_BASELINE = EVAL_DIR / "baselines" / "extraction.json"
DEFAULT_RESULTS_DIR = EVAL_DIR / "results"


class EvalError(RuntimeError):
    """The eval harness could not run."""


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _display_path(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(REPO_ROOT))
    except ValueError:
        return str(path)


def _prompt_hash(model: DataModel) -> str:
    payload = "\n".join([extract_module.SYSTEM_PROMPT, model.name, model.description, model.prompt_block()])
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


class RecordingCompletions:
    """Wraps the real client, capturing latency/content/usage per call."""

    def __init__(self, inner: Any):
        self.inner = inner
        self.records: list[dict[str, Any]] = []

    def create(self, **kwargs):
        started = time.perf_counter()
        try:
            response = self.inner.create(**kwargs)
        except Exception as exc:
            elapsed_ms = (time.perf_counter() - started) * 1000.0
            self.records.append(
                {"error": f"{type(exc).__name__}: {exc}", "latency_ms": elapsed_ms}
            )
            raise

        elapsed_ms = (time.perf_counter() - started) * 1000.0
        usage = getattr(response, "usage", None)
        try:
            content = response.choices[0].message.content or ""
        except Exception:
            content = ""
        prompt_tokens = int(getattr(usage, "prompt_tokens", 0) or 0)
        completion_tokens = int(getattr(usage, "completion_tokens", 0) or 0)
        total_tokens = int(getattr(usage, "total_tokens", 0) or 0)
        if not total_tokens:
            total_tokens = prompt_tokens + completion_tokens
        self.records.append(
            {
                "content": str(content),
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "total_tokens": total_tokens,
                "latency_ms": elapsed_ms,
            }
        )
        return response


class RecordingClient:
    def __init__(self, inner: Any):
        self.completions = RecordingCompletions(inner.chat.completions)
        self.chat = SimpleNamespace(completions=self.completions)


def _entry_calls(entry: dict[str, Any]) -> list[dict[str, Any]]:
    if isinstance(entry.get("calls"), list):
        calls = entry["calls"]
        if not calls or not all(isinstance(call, dict) for call in calls):
            raise EvalError("fixture 'calls' must be a non-empty list of objects")
        return calls
    return [entry]


class ReplayCompletions:
    def __init__(self, calls: list[dict[str, Any]]):
        self.calls = calls
        self.index = 0

    def create(self, **kwargs):
        if self.index < len(self.calls):
            entry = self.calls[self.index]
            self.index += 1
        elif len(self.calls) == 1:
            # A single recorded call (e.g. one error) replays on every retry.
            entry = self.calls[0]
        else:
            raise EvalError("ran out of recorded model calls for this case")

        if entry.get("error"):
            raise EvalError(f"recorded error: {entry['error']}")
        content = str(entry.get("content") or "")
        prompt_tokens = int(entry.get("prompt_tokens") or 0)
        completion_tokens = int(entry.get("completion_tokens") or 0)
        total_tokens = int(
            entry.get("total_tokens") or prompt_tokens + completion_tokens
        )
        message = SimpleNamespace(content=content, tool_calls=None)
        usage = SimpleNamespace(
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=total_tokens,
        )
        return SimpleNamespace(
            choices=[SimpleNamespace(message=message)], usage=usage
        )


class ReplayClient:
    def __init__(self, entry: dict[str, Any]):
        self.completions = ReplayCompletions(_entry_calls(entry))
        self.chat = SimpleNamespace(completions=self.completions)


def _meta_from_entries(entries: list[dict[str, Any]]) -> dict[str, Any]:
    latencies = [
        float(entry["latency_ms"])
        for entry in entries
        if entry.get("latency_ms") is not None
    ]
    return {
        "latency_ms": sum(latencies) if latencies else None,
        "prompt_tokens": sum(int(entry.get("prompt_tokens") or 0) for entry in entries),
        "completion_tokens": sum(
            int(entry.get("completion_tokens") or 0) for entry in entries
        ),
        "total_tokens": sum(int(entry.get("total_tokens") or 0) for entry in entries),
    }


def _fixture_entry(records: list[dict[str, Any]]) -> dict[str, Any]:
    if not records:
        return {"error": "extract made no model call", "latency_ms": None}
    if len(records) == 1:
        return records[0]
    return {"calls": records}


def _run_case(
    case: EvalCase,
    model: DataModel,
    cfg: LLMConfig,
    *,
    mode: str,
    fixture_entry: dict[str, Any] | None,
    inner_client: Any | None,
) -> tuple[CaseScore, Any, dict[str, Any], dict[str, Any] | None]:
    record: dict[str, Any] | None = None
    if mode == "replay":
        if fixture_entry is None:
            raise EvalError(f"no recorded response for case {case.id!r} in fixtures")
        client: Any = ReplayClient(fixture_entry)
        meta = _meta_from_entries(_entry_calls(fixture_entry))
    else:
        if inner_client is None:
            raise EvalError("live mode needs an LLM client")
        wrapper = RecordingClient(inner_client)
        client = wrapper
        result = extract_module.extract([case.item], model, client=client, llm_cfg=cfg)
        records = wrapper.completions.records
        record = _fixture_entry(records)
        meta = _meta_from_entries(records)
        score = score_case(case, result.rows, model, errors=result.errors)
        return score, result, meta, record

    result = extract_module.extract([case.item], model, client=client, llm_cfg=cfg)
    score = score_case(case, result.rows, model, errors=result.errors)
    return score, result, meta, record


def _serialize_case(
    case: EvalCase,
    score: CaseScore,
    result: Any,
    meta: dict[str, Any],
) -> dict[str, Any]:
    return {
        "id": case.id,
        "passed": score.passed,
        "expect_no_row": case.expect_no_row,
        "expected": case.expected,
        "extracted": result.rows,
        "errors": result.errors,
        "fields": [asdict(f) for f in score.fields],
        "required": {
            "present": score.required_present,
            "total": score.required_total,
        },
        "hallucinated": score.hallucinated,
        "hallucination_opportunities": score.hallucination_opportunities,
        "fatal_error": score.fatal_error,
        "latency_ms": meta["latency_ms"],
        "prompt_tokens": meta["prompt_tokens"],
        "completion_tokens": meta["completion_tokens"],
        "total_tokens": meta["total_tokens"],
    }


def _load_fixture(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise EvalError(f"fixture file not found: {path}")
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise EvalError(f"invalid fixture file {path}: {exc}") from None
    if not isinstance(data, dict) or not isinstance(data.get("cases"), dict):
        raise EvalError(f"fixture file {path} must be an object with a 'cases' mapping")
    return data


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def run_eval(
    cases: list[EvalCase],
    model: DataModel,
    cfg: LLMConfig,
    *,
    mode: str,
    fixture: dict[str, Any] | None = None,
    inner_client: Any | None = None,
    price_in: float | None = None,
    price_out: float | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any], dict[str, dict[str, Any]]]:
    fixture_cases = fixture.get("cases", {}) if fixture else {}
    case_reports: list[dict[str, Any]] = []
    scores: list[CaseScore] = []
    latencies: list[float] = []
    prompt_tokens = completion_tokens = total_tokens = 0
    recorded: dict[str, dict[str, Any]] = {}

    for case in cases:
        entry = fixture_cases.get(case.id) if mode == "replay" else None
        score, result, meta, record = _run_case(
            case,
            model,
            cfg,
            mode=mode,
            fixture_entry=entry,
            inner_client=inner_client,
        )
        scores.append(score)
        case_reports.append(_serialize_case(case, score, result, meta))
        if meta["latency_ms"] is not None:
            latencies.append(float(meta["latency_ms"]))
        prompt_tokens += meta["prompt_tokens"]
        completion_tokens += meta["completion_tokens"]
        total_tokens += meta["total_tokens"]
        if mode == "record":
            recorded[case.id] = record or {"error": "extract made no model call", "latency_ms": None}

    metrics = summarize(
        scores,
        latencies,
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        total_tokens=total_tokens,
        price_in=price_in,
        price_out=price_out,
    )
    return case_reports, metrics.to_dict(), recorded


def _format_value(value: Any) -> str:
    if value is None:
        return "-"
    if isinstance(value, float):
        if value != 0 and abs(value) < 1e-4:
            return f"{value:.6f}"
        return f"{value:.4f}"
    return str(value)


COMPARE_METRICS = (
    "case_pass_rate",
    "field_accuracy",
    "required_field_pass_rate",
    "hallucination_rate",
    "mean_latency_ms",
    "prompt_tokens",
    "completion_tokens",
    "total_tokens",
    "estimated_cost_usd",
)


def compare_metrics(baseline: dict[str, Any], current: dict[str, Any]) -> list[str]:
    lines = []
    for key in COMPARE_METRICS:
        b = baseline.get(key)
        c = current.get(key)
        if b is None and c is None:
            continue
        delta = None
        if isinstance(b, (int, float)) and isinstance(c, (int, float)):
            delta = c - b
        delta_text = "n/a" if delta is None else f"{delta:+.4f}"
        lines.append(
            f"  {key:<28} baseline={_format_value(b):<12} current={_format_value(c):<12} delta={delta_text}"
        )
    return lines


def regression_reasons(baseline: dict[str, Any], current: dict[str, Any]) -> list[str]:
    reasons: list[str] = []
    for key in ("case_pass_rate", "field_accuracy", "required_field_pass_rate"):
        b, c = baseline.get(key), current.get(key)
        if b is not None and c is not None and c < b - 1e-12:
            reasons.append(f"{key} dropped from {b:.4f} to {c:.4f}")
    for key in ("hallucination_rate", "total_tokens", "estimated_cost_usd"):
        b, c = baseline.get(key), current.get(key)
        if b is not None and c is not None and c > b + 1e-12:
            reasons.append(f"{key} increased from {b:.4f} to {c:.4f}")
    return reasons


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m evals.extraction")
    parser.add_argument("--mode", choices=("replay", "live", "record"), default="replay")
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--data-model", type=Path, default=DEFAULT_DATA_MODEL)
    parser.add_argument("--fixtures", type=Path, default=DEFAULT_FIXTURES)
    parser.add_argument("--baseline", type=Path, default=DEFAULT_BASELINE)
    parser.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    parser.add_argument("--price-in", type=float, default=None, help="USD per 1M prompt tokens")
    parser.add_argument("--price-out", type=float, default=None, help="USD per 1M completion tokens")
    parser.add_argument("--write-baseline", action="store_true")
    parser.add_argument("--no-compare", action="store_true")
    parser.add_argument("--fail-on-regression", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    load_dotenv()

    try:
        cases = load_cases(args.dataset)
        model = load_data_model(args.data_model)
    except Exception as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    fixture: dict[str, Any] | None = None
    inner_client: Any | None = None
    try:
        if args.mode == "replay":
            fixture = _load_fixture(args.fixtures)
            fixture_model = str(fixture.get("model") or "replay-model")
            cfg = LLMConfig("extract", "replay://", "replay", fixture_model)
        else:
            cfg = llm_config("extract")
            from openai import OpenAI

            inner_client = OpenAI(
                base_url=cfg.base_url,
                api_key=cfg.api_key,
                default_headers=cfg.headers or None,
            )

        case_reports, metrics, recorded = run_eval(
            cases,
            model,
            cfg,
            mode=args.mode,
            fixture=fixture,
            inner_client=inner_client,
            price_in=args.price_in,
            price_out=args.price_out,
        )
    except Exception as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    report = {
        "kind": "extraction_eval",
        "mode": args.mode,
        "generated_at": _now(),
        "model": cfg.model,
        "dataset": _display_path(args.dataset),
        "dataset_hash": file_sha256(args.dataset),
        "data_model": _display_path(args.data_model),
        "data_model_hash": file_sha256(args.data_model),
        "prompt_hash": _prompt_hash(model),
        "pricing": {
            "prompt_per_million_usd": args.price_in,
            "completion_per_million_usd": args.price_out,
        },
        "metrics": metrics,
        "cases": case_reports,
    }

    if args.mode == "record":
        fixture_payload = {
            "version": 1,
            "model": cfg.model,
            "recorded_at": _now(),
            "cases": recorded,
        }
        _write_json(args.fixtures, fixture_payload)
        print(f"wrote fixtures: {args.fixtures}")

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    result_path = args.results_dir / f"{stamp}.json"
    _write_json(result_path, report)

    if args.write_baseline:
        _write_json(args.baseline, report)
        print(f"wrote baseline: {args.baseline}")

    print(f"extraction eval [{args.mode}] model={cfg.model}")
    print(
        "  cases={cases} passed={passed} pass_rate={rate} field_accuracy={acc} "
        "hallucination_rate={hall}".format(
            cases=metrics["cases"],
            passed=metrics["passed_cases"],
            rate=_format_value(metrics["case_pass_rate"]),
            acc=_format_value(metrics["field_accuracy"]),
            hall=_format_value(metrics["hallucination_rate"]),
        )
    )
    print(
        "  latency_ms mean={mean} p50={p50} p95={p95}".format(
            mean=_format_value(metrics["mean_latency_ms"]),
            p50=_format_value(metrics["p50_latency_ms"]),
            p95=_format_value(metrics["p95_latency_ms"]),
        )
    )
    print(
        "  tokens prompt={p} completion={c} total={t} cost_usd={cost}".format(
            p=metrics["prompt_tokens"],
            c=metrics["completion_tokens"],
            t=metrics["total_tokens"],
            cost=_format_value(metrics["estimated_cost_usd"]),
        )
    )
    failed = [c for c in case_reports if not c["passed"]]
    if failed:
        print(f"  failed cases ({len(failed)}): " + ", ".join(c["id"] for c in failed))

    regression: list[str] = []
    if not args.no_compare and args.baseline.exists() and not args.write_baseline:
        try:
            baseline = json.loads(args.baseline.read_text(encoding="utf-8"))
            baseline_metrics = baseline.get("metrics", {})
        except Exception as exc:  # noqa: BLE001
            print(f"warning: could not read baseline {args.baseline}: {exc}", file=sys.stderr)
            baseline_metrics = {}
        if baseline_metrics:
            print("baseline comparison:")
            for line in compare_metrics(baseline_metrics, metrics):
                print(line)
            regression = regression_reasons(baseline_metrics, metrics)

    print(f"wrote result: {result_path}")
    if regression:
        print("regressions:")
        for reason in regression:
            print(f"  - {reason}")
        if args.fail_on_regression:
            return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
