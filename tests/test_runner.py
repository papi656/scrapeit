from types import SimpleNamespace

import pytest

from scrapeit import runner
from scrapeit.config import SinkConfig
from scrapeit.datamodel import DataModel
from scrapeit.fetcher import FetchError, Page
from scrapeit.models import Item, RunRecord, Source
from scrapeit.reader import ReadError, ReadResult
from scrapeit.replay import StageOutcome


def source(**overrides):
    values = dict(
        id="test:source",
        url="https://example.com/",
        sort_urls={"latest": "https://example.com/latest"},
    )
    values.update(overrides)
    return Source(**values)


def read_result(**overrides):
    values = dict(
        items=[Item(title="T", url="https://example.com/1", body="B")],
        turns=2,
        llm_calls=2,
        tokens=10,
        errors=[],
    )
    values.update(overrides)
    return ReadResult(**values)


def extract_result(rows=None, **overrides):
    values = dict(
        rows=rows if rows is not None else [{"question": "Q", "_source_url": "https://example.com/1"}],
        errors=[],
        llm_calls=1,
        tokens=5,
    )
    values.update(overrides)
    return SimpleNamespace(**values)


def sink_cfg(**overrides):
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


def patch_source_io(monkeypatch, *, read=None, extract=None, post=None, cfg=None):
    events = []

    def fake_open_page(url):
        events.append(("open_page", url))
        return Page(url=url, target_id="t")

    def fake_read(page, src, sort, cap, use_replay=True):
        if read is not None:
            return read(page, src, sort, cap, use_replay)
        return StageOutcome(result=read_result(), page=page, mode="explore")

    monkeypatch.setattr(runner, "open_page", fake_open_page)
    monkeypatch.setattr(runner, "close_page", lambda page: events.append(("close_page", page.target_id)))
    monkeypatch.setattr(runner, "_read", fake_read)
    monkeypatch.setattr(runner, "write_staging", lambda src, sort, result: events.append(("write_staging", src.id, sort)))
    monkeypatch.setattr(runner.extract_module, "extract", extract or (lambda items, model: extract_result()))
    monkeypatch.setattr(runner, "write_extracted", lambda src, sort, name, rows: events.append(("write_extracted", name, rows)))
    monkeypatch.setattr(runner, "sink_config", lambda: cfg or sink_cfg())
    monkeypatch.setattr(runner, "post", post or (lambda src, sort, name, rows, c: (True, None)))
    return events


def test_run_source_success(monkeypatch):
    events = patch_source_io(monkeypatch)
    record = runner.run_source(source(), "latest", 10, DataModel("m", "", []))

    assert record.error is None
    assert record.items_returned == 1
    assert record.items_extracted == 1
    assert record.turns == 2
    assert record.llm_calls == 2
    assert record.tokens == 10
    assert record.extract_llm_calls == 1
    assert record.extract_tokens == 5
    assert record.posted is True
    assert record.sort == "latest"
    assert record.count_cap == 10
    assert record.mode == "explore"
    assert record.wall_seconds >= 0
    assert events == [
        ("open_page", "https://example.com/latest"),
        ("write_staging", "test:source", "latest"),
        ("write_extracted", "m", [{"question": "Q", "_source_url": "https://example.com/1"}]),
        ("close_page", "t"),
    ]


def test_run_source_records_replay_mode_and_swapped_page(monkeypatch):
    events = []
    original = Page(url="https://example.com/latest", target_id="t")
    fresh = Page(url="https://example.com/latest", target_id="fresh")

    def fake_open(url):
        events.append(("open_page", url))
        return original

    def fake_read(page, src, sort, cap, use_replay=True):
        events.append(("read", sort, cap, use_replay))
        return StageOutcome(result=read_result(), page=fresh, mode="replay", recipe_written=True)

    monkeypatch.setattr(runner, "open_page", fake_open)
    monkeypatch.setattr(runner, "close_page", lambda page: events.append(("close_page", page.target_id)))
    monkeypatch.setattr(runner, "_read", fake_read)
    monkeypatch.setattr(runner, "write_staging", lambda *a: events.append(("write_staging",)))
    monkeypatch.setattr(runner.extract_module, "extract", lambda items, model: extract_result())
    monkeypatch.setattr(runner, "write_extracted", lambda *a: None)
    monkeypatch.setattr(runner, "sink_config", lambda: sink_cfg())
    monkeypatch.setattr(runner, "post", lambda *a: (True, None))

    record = runner.run_source(
        source(), "latest", 10, DataModel("m", "", []), use_replay=True
    )

    assert record.mode == "replay"
    assert record.recipe_written is True
    assert ("read", "latest", 10, True) in events
    assert ("close_page", "fresh") in events
    assert ("close_page", "t") not in events


def test_run_source_unsupported_sort(monkeypatch):
    events = patch_source_io(monkeypatch)
    record = runner.run_source(source(), "hottest", 10, None)
    assert record.error and record.error.startswith("unsupported sort:")
    assert events == []
    assert record.wall_seconds >= 0


def test_run_source_zero_items_is_error(monkeypatch):
    events = patch_source_io(
        monkeypatch,
        read=lambda p, s, sort, c, r=True: StageOutcome(
            result=read_result(items=[], turns=1, llm_calls=1, tokens=2), page=p, mode="explore"
        ),
    )
    record = runner.run_source(source(), "latest", 10, DataModel("m", "", []))
    assert "0 items extracted - possible login wall or unreadable structure" in record.error
    assert "extraction produced 0 rows" not in record.error
    assert record.posted is False
    assert record.items_returned == 0
    assert ("close_page", "t") in events


def test_run_source_extraction_failure_is_recorded(monkeypatch):
    patch_source_io(monkeypatch, extract=lambda items, model: extract_result(rows=[], errors=["bad json"]))
    record = runner.run_source(source(), "latest", 10, DataModel("m", "", []))
    assert record.error == "bad json; extraction produced 0 rows"
    assert record.items_extracted == 0
    assert record.posted is False


def test_run_source_no_extract(monkeypatch):
    called = []

    def fake_extract(items, model):
        called.append(1)
        return extract_result()

    patch_source_io(monkeypatch, extract=fake_extract)
    record = runner.run_source(source(), "latest", 10, DataModel("m", "", []), do_extract=False)
    assert called == []
    assert record.items_returned == 1
    assert record.items_extracted == 0
    assert record.error is None
    assert record.posted is False


def test_run_source_no_post(monkeypatch):
    called = []

    def fake_post(*args):
        called.append(args)
        return False, "should not be called"

    patch_source_io(monkeypatch, post=fake_post)
    record = runner.run_source(source(), "latest", 10, DataModel("m", "", []), do_post=False)
    assert called == []
    assert record.posted is False
    assert record.error is None


def test_run_source_post_error_is_recorded(monkeypatch):
    patch_source_io(monkeypatch, post=lambda *args: (False, "POST failed after 4 attempts: offline"))
    record = runner.run_source(source(), "latest", 10, DataModel("m", "", []))
    assert record.posted is False
    assert record.error == "POST failed after 4 attempts: offline"


def test_run_source_fetch_error(monkeypatch):
    events = []

    def fake_open_page(url):
        raise FetchError("no chrome")

    monkeypatch.setattr(runner, "open_page", fake_open_page)
    monkeypatch.setattr(runner, "close_page", lambda page: events.append(page))
    record = runner.run_source(source(), "latest", 10, DataModel("m", "", []))
    assert record.error == "FetchError: no chrome"
    assert events == []
    assert record.wall_seconds >= 0


def test_run_source_read_error(monkeypatch):
    def fake_read(page, src, sort, cap, use_replay=True):
        raise ReadError("too many turns")

    patch_source_io(monkeypatch, read=fake_read)
    record = runner.run_source(source(), "latest", 10, DataModel("m", "", []))
    assert record.error == "ReadError: too many turns"


def test_run_source_unexpected_error_is_isolated(monkeypatch, capsys):
    def fake_read(page, src, sort, cap, use_replay=True):
        raise ValueError("surprise")

    patch_source_io(monkeypatch, read=fake_read)
    record = runner.run_source(source(), "latest", 10, DataModel("m", "", []))
    assert record.error == "ValueError: surprise"
    assert "ValueError: surprise" in capsys.readouterr().err


def test_run_source_data_model_none_skips_extract(monkeypatch):
    called = []
    patch_source_io(monkeypatch, extract=lambda *args: called.append(1))
    record = runner.run_source(source(), "latest", 10, None)
    assert called == []
    assert record.error is None
    assert record.items_extracted == 0
    assert record.posted is False


def test_run_all_runs_each_source_and_writes_records(monkeypatch, capsys):
    srcs = [source(), source(id="test:second", url="https://example.com/2", sort_urls={"latest": "https://example.com/2/latest"})]
    records = [
        RunRecord("test:source", "now", "explore", "latest", 5, items_returned=1, items_extracted=1, turns=2, tokens=10, wall_seconds=1.0),
        RunRecord("test:second", "now", "explore", "latest", 5, error="boom", wall_seconds=0.5),
    ]
    seen = []
    written = []

    monkeypatch.setattr(runner, "load_sources", lambda path: seen.append(("sources", path)) or srcs)
    monkeypatch.setattr(runner, "load_data_model", lambda path: seen.append(("model", path)) or DataModel("m", "", []))
    monkeypatch.setattr(runner, "sink_config", lambda: sink_cfg())

    def fake_run_source(src, sort, count, model, *, do_extract=True, do_post=True, use_replay=True):
        seen.append(("run_source", src.id, sort, count, model.name, do_extract, do_post))
        assert use_replay is True
        return records[len([s for s in seen if s[0] == "run_source"]) - 1]

    monkeypatch.setattr(runner, "run_source", fake_run_source)
    monkeypatch.setattr(runner, "write_run_record", lambda record: written.append(record))

    result = runner.run_all("latest", 5, "custom-sources.yaml", "custom-model.yaml")

    assert result == records
    assert written == records
    assert seen == [
        ("sources", "custom-sources.yaml"),
        ("model", "custom-model.yaml"),
        ("run_source", "test:source", "latest", 5, "m", True, True),
        ("run_source", "test:second", "latest", 5, "m", True, True),
    ]
    out = capsys.readouterr().out
    assert "[test:source] OK - 1 items, 1 extracted, 2 turns, 1.0s (explore)" in out
    assert "[test:second] FAILED (boom)" in out


def test_run_all_warns_when_no_endpoint(monkeypatch, capsys):
    monkeypatch.setattr(runner, "load_sources", lambda path: [source()])
    monkeypatch.setattr(runner, "load_data_model", lambda path: DataModel("m", "", []))
    monkeypatch.setattr(runner, "sink_config", lambda: sink_cfg(endpoint_url=None))
    monkeypatch.setattr(runner, "run_source", lambda *a, **kw: RunRecord("test:source", "now", "explore", "latest", 5))
    monkeypatch.setattr(runner, "write_run_record", lambda record: None)

    runner.run_all("latest", 5)
    out = capsys.readouterr().out
    assert "SINK_ENDPOINT_URL is not set" in out


def test_run_all_skips_model_load_when_no_extract(monkeypatch):
    monkeypatch.setattr(runner, "load_sources", lambda path: [])
    monkeypatch.setattr(runner, "load_data_model", lambda path: (_ for _ in ()).throw(AssertionError("should not load")))
    monkeypatch.setattr(runner, "sink_config", lambda: sink_cfg())
    assert runner.run_all("latest", 5, do_extract=False) == []


def test_run_all_no_post_skips_sink_config(monkeypatch):
    monkeypatch.setattr(runner, "load_sources", lambda path: [])
    monkeypatch.setattr(runner, "load_data_model", lambda path: DataModel("m", "", []))
    monkeypatch.setattr(
        runner,
        "sink_config",
        lambda: (_ for _ in ()).throw(AssertionError("sink_config should not be called")),
    )
    assert runner.run_all("latest", 5, do_post=False) == []
