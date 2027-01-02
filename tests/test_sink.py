import json
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest

from scrapeit import sink
from scrapeit.config import SinkConfig
from scrapeit.models import Item, RunRecord, Source


@pytest.fixture(autouse=True)
def _no_jitter(monkeypatch):
    monkeypatch.setattr(sink.random, "uniform", lambda low, high: 0.0)


def cfg(**overrides):
    values = dict(
        endpoint_url="http://localhost:8010/questions",
        auth_header="Authorization",
        auth_scheme="Bearer",
        auth_token=None,
        mode="batch",
        max_retries=3,
        timeout=30.0,
    )
    values.update(overrides)
    return SinkConfig(**values)


def response(status: int, text: str = "body", headers: dict[str, str] | None = None):
    return httpx.Response(
        status,
        text=text,
        headers=headers,
        request=httpx.Request("POST", "http://test"),
    )


def source():
    return Source(id="reddit:r/Test", url="https://example.com/r", sort_urls={})


def test_write_staging_payload(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    result = SimpleNamespace(items=[Item(title="T", url="https://example.com/1", body="B")])
    path = sink.write_staging(source(), "latest", result)

    assert path.parent == Path("_staging")
    assert path.name.startswith("reddit__r_Test__latest__")
    payload = json.loads(path.read_text())
    assert payload["source_id"] == "reddit:r/Test"
    assert payload["source_url"] == "https://example.com/r"
    assert payload["sort"] == "latest"
    assert payload["items"][0]["title"] == "T"
    assert payload["items"][0]["body"] == "B"


def test_write_extracted_payload(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    rows = [{"question": "Q", "_source_url": "https://example.com/1"}]
    path = sink.write_extracted(source(), "hottest", "interview_question", rows)
    assert path.name.startswith("reddit__r_Test__hottest__")
    assert path.name.endswith("__extracted.json")
    payload = json.loads(path.read_text())
    assert payload["data_model"] == "interview_question"
    assert payload["items"] == rows


def test_write_run_record_payload(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    record = RunRecord(
        source_id="reddit:r/Test",
        started_at="2026-01-02T03:04:05+00:00",
        mode="explore",
        sort="latest",
        count_cap=10,
        items_returned=4,
    )
    path = sink.write_run_record(record)
    assert path.parent == Path("runs")
    assert path.name == "reddit__r_Test__2026-01-02T030405+0000.json"
    assert json.loads(path.read_text())["items_returned"] == 4


def test_headers_with_and_without_token():
    assert sink._headers(cfg()) == {"Content-Type": "application/json"}
    headers = sink._headers(cfg(auth_header="X-Api-Key", auth_scheme="Token", auth_token="secret"))
    assert headers == {"Content-Type": "application/json", "X-Api-Key": "Token secret"}
    headers = sink._headers(cfg(auth_header="X-Api-Key", auth_scheme="", auth_token="secret"))
    assert headers["X-Api-Key"] == "secret"


def test_payload_shape():
    rows = [{"question": "Q"}]
    body = sink._payload(source(), "latest", "interview_question", rows)
    assert body["data_model"] == "interview_question"
    assert body["source"] == {
        "id": "reddit:r/Test",
        "url": "https://example.com/r",
        "sort": "latest",
    }
    assert body["count"] == 1
    assert body["items"] == rows


def test_post_no_endpoint_or_no_rows():
    assert sink.post(source(), "latest", "m", [{"a": 1}], cfg(endpoint_url=None)) == (False, None)
    assert sink.post(source(), "latest", "m", [], cfg()) == (False, None)


def test_post_batch_one_request(monkeypatch):
    calls = []

    def fake_post(url, **kwargs):
        calls.append((url, kwargs))
        return response(200)

    monkeypatch.setattr(sink.httpx, "post", fake_post)
    rows = [{"a": 1}, {"a": 2}]
    posted, error = sink.post(source(), "latest", "m", rows, cfg(auth_token="tok"))

    assert (posted, error) == (True, None)
    assert len(calls) == 1
    url, kwargs = calls[0]
    assert url == "http://localhost:8010/questions"
    assert kwargs["headers"]["Authorization"] == "Bearer tok"
    assert kwargs["json"]["items"] == rows
    assert kwargs["timeout"] == 30.0


def test_post_item_mode_one_request_per_row(monkeypatch):
    calls = []

    def fake_post(url, **kwargs):
        calls.append(kwargs["json"])
        return response(200)

    monkeypatch.setattr(sink.httpx, "post", fake_post)
    rows = [{"a": 1}, {"a": 2}]
    posted, error = sink.post(source(), "latest", "m", rows, cfg(mode="item"))

    assert (posted, error) == (True, None)
    assert [call["items"] for call in calls] == [[{"a": 1}], [{"a": 2}]]


def test_post_retries_5xx_then_succeeds(monkeypatch):
    statuses = [response(500), response(200)]
    calls = []
    sleeps = []

    def fake_post(url, **kwargs):
        calls.append(1)
        return statuses.pop(0)

    monkeypatch.setattr(sink.httpx, "post", fake_post)
    monkeypatch.setattr(sink.time, "sleep", sleeps.append)
    posted, error = sink.post(source(), "latest", "m", [{"a": 1}], cfg(max_retries=2))

    assert (posted, error) == (True, None)
    assert len(calls) == 2
    assert sleeps == [1]


def test_post_4xx_is_not_retried(monkeypatch):
    calls = []
    sleeps = []

    def fake_post(url, **kwargs):
        calls.append(1)
        return response(400, "bad payload")

    monkeypatch.setattr(sink.httpx, "post", fake_post)
    monkeypatch.setattr(sink.time, "sleep", sleeps.append)
    posted, error = sink.post(source(), "latest", "m", [{"a": 1}], cfg(max_retries=3))

    assert posted is False
    assert "HTTP 400" in error
    assert "bad payload" in error
    assert len(calls) == 1
    assert sleeps == []


def test_post_429_is_retried(monkeypatch):
    statuses = [response(429), response(201)]
    calls = []

    def fake_post(url, **kwargs):
        calls.append(1)
        return statuses.pop(0)

    monkeypatch.setattr(sink.httpx, "post", fake_post)
    monkeypatch.setattr(sink.time, "sleep", lambda s: None)
    posted, error = sink.post(source(), "latest", "m", [{"a": 1}], cfg(max_retries=1))
    assert (posted, error) == (True, None)
    assert len(calls) == 2


def test_post_exhausts_retries(monkeypatch):
    calls = []
    sleeps = []

    def fake_post(url, **kwargs):
        calls.append(1)
        raise httpx.ConnectError("offline")

    monkeypatch.setattr(sink.httpx, "post", fake_post)
    monkeypatch.setattr(sink.time, "sleep", sleeps.append)
    posted, error = sink.post(source(), "latest", "m", [{"a": 1}], cfg(max_retries=2))

    assert posted is False
    assert error.startswith("POST failed after 3 attempts:")
    assert "ConnectError" in error
    assert len(calls) == 3
    assert sleeps == [1, 2]


def test_post_302_redirect_is_permanent_not_success(monkeypatch):
    calls = []
    sleeps = []

    def fake_post(url, **kwargs):
        calls.append(1)
        return response(302, headers={"location": "https://other.example/x"})

    monkeypatch.setattr(sink.httpx, "post", fake_post)
    monkeypatch.setattr(sink.time, "sleep", sleeps.append)
    posted, error = sink.post(source(), "latest", "m", [{"a": 1}], cfg(max_retries=3))

    assert posted is False
    assert "redirected: HTTP 302" in error
    assert len(calls) == 1
    assert sleeps == []


def test_post_408_is_retried(monkeypatch):
    statuses = [response(408), response(200)]
    calls = []

    def fake_post(url, **kwargs):
        calls.append(1)
        return statuses.pop(0)

    monkeypatch.setattr(sink.httpx, "post", fake_post)
    monkeypatch.setattr(sink.time, "sleep", lambda s: None)
    posted, error = sink.post(source(), "latest", "m", [{"a": 1}], cfg(max_retries=1))
    assert (posted, error) == (True, None)
    assert len(calls) == 2


def test_post_honors_retry_after_header(monkeypatch):
    statuses = [response(429, headers={"retry-after": "2.5"}), response(200)]
    sleeps = []

    monkeypatch.setattr(sink.httpx, "post", lambda url, **kwargs: statuses.pop(0))
    monkeypatch.setattr(sink.time, "sleep", sleeps.append)
    posted, error = sink.post(source(), "latest", "m", [{"a": 1}], cfg(max_retries=1))
    assert (posted, error) == (True, None)
    assert sleeps == [2.5]


def test_retry_delay_has_bounded_jitter(monkeypatch):
    monkeypatch.setattr(sink.random, "uniform", lambda low, high: high)
    assert sink._retry_delay(0) == pytest.approx(1.25)
    assert sink._retry_delay(1, retry_after=0.8) == pytest.approx(1.0)
    assert sink._retry_delay(0, retry_after=0) == 0.0
