import json

import pytest

from conftest import fake_response, fake_tool_call, llm_cfg
from scrapeit import reader
from scrapeit.fetcher import Page
from scrapeit.models import Source


def page():
    return Page(url="https://example.com/feed", target_id="t", title="Feed")


def source():
    return Source(id="test:source", url="https://example.com/feed")


def inspect_result(expr):
    if "document.body.innerText" in expr:
        return "seed page text"
    if "anchors" in expr:
        return '{"anchors": 2, "headings": 1, "lists": 1, "articleish": 1}'
    if expr == "1+1":
        return 2
    if expr == "boom":
        raise RuntimeError("probe failed")
    raise AssertionError(f"unexpected inspect expr: {expr}")


def finish_call(items, call_id="finish"):
    return fake_tool_call("finish", {"items": items}, call_id=call_id)


def test_read_explores_then_finishes(make_fake_client, monkeypatch):
    inspects = []

    def fake_inspect(expr):
        inspects.append(expr)
        return inspect_result(expr)

    monkeypatch.setattr(reader, "inspect", fake_inspect)
    client = make_fake_client(
        [
            fake_response(tool_calls=[fake_tool_call("inspect", {"js_expr": "1+1"})]),
            fake_response(
                tool_calls=[finish_call([{"title": "Post", "url": "https://example.com/p", "body": "B", "score": 3}])],
                total_tokens=30,
            ),
        ]
    )

    result = reader.read(page(), source(), 10, client=client, llm_cfg=llm_cfg("scrape"))

    assert result.items[0].title == "Post"
    assert result.items[0].url == "https://example.com/p"
    assert result.items[0].score == 3
    assert result.turns == 2
    assert result.llm_calls == 2
    assert result.tokens == 30
    assert result.errors == []

    assert len(client.completions.calls) == 2
    first = client.completions.calls[0]
    assert first["model"] == "fake-model"
    assert first["tools"]
    assert first["tool_choice"] == "auto"
    assert "test:source" in first["messages"][1]["content"]
    assert "seed page text" in first["messages"][1]["content"]
    assert inspects[-1] == "1+1"

    second_messages = client.completions.calls[1]["messages"]
    assert {"role": "tool", "tool_call_id": "call_1", "content": "2"} in second_messages


def test_seed_probes_failure_is_reported_not_fatal(make_fake_client, monkeypatch):
    def fake_inspect(expr):
        raise RuntimeError("no dom")

    monkeypatch.setattr(reader, "inspect", fake_inspect)
    client = make_fake_client([fake_response(tool_calls=[finish_call([])])])

    result = reader.read(page(), source(), 10, client=client, llm_cfg=llm_cfg("scrape"))
    assert result.items == []
    seed_content = client.completions.calls[0]["messages"][1]["content"]
    assert "<probe failed: RuntimeError>" in seed_content


def test_malformed_tool_arguments_are_reported(make_fake_client, monkeypatch):
    monkeypatch.setattr(reader, "inspect", inspect_result)
    client = make_fake_client(
        [
            fake_response(tool_calls=[fake_tool_call("inspect", "{not json")]),
            fake_response(tool_calls=[finish_call([])]),
        ]
    )
    reader.read(page(), source(), 10, client=client, llm_cfg=llm_cfg("scrape"))
    tool_messages = [m for m in client.completions.calls[1]["messages"] if m["role"] == "tool"]
    assert "not valid JSON" in tool_messages[-1]["content"]


def test_unknown_tool_is_reported(make_fake_client, monkeypatch):
    monkeypatch.setattr(reader, "inspect", inspect_result)
    client = make_fake_client(
        [
            fake_response(tool_calls=[fake_tool_call("click", {})]),
            fake_response(tool_calls=[finish_call([])]),
        ]
    )
    reader.read(page(), source(), 10, client=client, llm_cfg=llm_cfg("scrape"))
    tool_messages = [m for m in client.completions.calls[1]["messages"] if m["role"] == "tool"]
    assert tool_messages[-1]["content"] == "ERROR: unknown tool 'click'"


def test_inspect_exception_is_returned_as_tool_error(make_fake_client, monkeypatch):
    monkeypatch.setattr(reader, "inspect", inspect_result)
    client = make_fake_client(
        [
            fake_response(tool_calls=[fake_tool_call("inspect", {"js_expr": "boom"})]),
            fake_response(tool_calls=[finish_call([])]),
        ]
    )
    reader.read(page(), source(), 10, client=client, llm_cfg=llm_cfg("scrape"))
    tool_messages = [m for m in client.completions.calls[1]["messages"] if m["role"] == "tool"]
    assert "RuntimeError: probe failed" in tool_messages[-1]["content"]


def test_no_tool_calls_gets_a_nudge(make_fake_client, monkeypatch):
    monkeypatch.setattr(reader, "inspect", inspect_result)
    client = make_fake_client(
        [
            fake_response(content="thinking"),
            fake_response(tool_calls=[finish_call([])]),
        ]
    )
    reader.read(page(), source(), 10, client=client, llm_cfg=llm_cfg("scrape"))
    second_messages = client.completions.calls[1]["messages"]
    assert {"role": "user", "content": "Use a tool: inspect, scroll, or finish."} in second_messages


def test_scroll_tool_error_is_returned_not_fatal(make_fake_client, monkeypatch):
    monkeypatch.setattr(reader, "inspect", inspect_result)

    def broken_scroll(page):
        raise RuntimeError("tab crashed")

    monkeypatch.setattr(reader, "scroll_once", broken_scroll)
    client = make_fake_client(
        [
            fake_response(tool_calls=[fake_tool_call("scroll", {})]),
            fake_response(tool_calls=[finish_call([{"title": "T", "url": "https://example.com/t"}])]),
        ]
    )
    result = reader.read(page(), source(), 10, client=client, llm_cfg=llm_cfg("scrape"))
    assert len(result.items) == 1
    tool_messages = [m for m in client.completions.calls[1]["messages"] if m["role"] == "tool"]
    assert tool_messages[-1]["content"] == "ERROR: RuntimeError: tab crashed"


def test_scroll_tool_uses_budget(make_fake_client, monkeypatch):
    monkeypatch.setattr(reader, "inspect", inspect_result)
    events = []
    monkeypatch.setattr(reader, "scroll_once", lambda p: events.append(p) or "scrolled once")
    client = make_fake_client(
        [
            fake_response(tool_calls=[fake_tool_call("scroll", {})]),
            fake_response(tool_calls=[finish_call([])]),
        ]
    )
    reader.read(page(), source(), 10, client=client, llm_cfg=llm_cfg("scrape"))
    assert len(events) == 1
    tool_messages = [m for m in client.completions.calls[1]["messages"] if m["role"] == "tool"]
    assert tool_messages[-1]["content"] == "scrolled once"


def test_max_turns_raises_read_error(make_fake_client, monkeypatch):
    monkeypatch.setattr(reader, "inspect", inspect_result)
    monkeypatch.setattr(reader, "MAX_TURNS", 2)
    client = make_fake_client(
        [
            fake_response(tool_calls=[fake_tool_call("inspect", {"js_expr": "1+1"})]),
            fake_response(tool_calls=[fake_tool_call("inspect", {"js_expr": "1+1"})]),
        ]
    )
    with pytest.raises(reader.ReadError, match="exploration exceeded 2 turns for test:source"):
        reader.read(page(), source(), 10, client=client, llm_cfg=llm_cfg("scrape"))


def test_finish_drops_invalid_items_and_applies_cap(make_fake_client, monkeypatch):
    monkeypatch.setattr(reader, "inspect", inspect_result)
    client = make_fake_client(
        [
            fake_response(
                tool_calls=[
                    finish_call(
                        [
                            {"title": "no url"},
                            {"url": "https://example.com/no-title"},
                            {"title": "one", "url": "https://example.com/1"},
                            {"title": "two", "url": "https://example.com/2"},
                        ]
                    )
                ]
            )
        ]
    )
    result = reader.read(page(), source(), 1, client=client, llm_cfg=llm_cfg("scrape"))
    assert [item.title for item in result.items] == ["one"]
    assert len(result.errors) == 2
    assert "item 0 dropped" in result.errors[0]
    assert "item 1 dropped" in result.errors[1]


def test_read_records_trace_of_inspect_scroll_and_failed_inspect(make_fake_client, monkeypatch):
    def fake_inspect(expr):
        if expr == "boom":
            raise RuntimeError("probe failed")
        return inspect_result(expr)

    monkeypatch.setattr(reader, "inspect", fake_inspect)
    monkeypatch.setattr(reader, "scroll_once", lambda p: "scrolled down 1200px; 2 scrolls remaining")
    client = make_fake_client(
        [
            fake_response(tool_calls=[fake_tool_call("inspect", {"js_expr": "1+1"}, "c1")]),
            fake_response(tool_calls=[fake_tool_call("inspect", {"js_expr": "boom"}, "c2")]),
            fake_response(tool_calls=[fake_tool_call("scroll", {}, "c3")]),
            fake_response(
                tool_calls=[finish_call([{"title": "Post", "url": "https://example.com/p"}])]
            ),
        ]
    )

    result = reader.read(page(), source(), 10, client=client, llm_cfg=llm_cfg("scrape"))

    assert [step.op for step in result.trace.steps] == ["inspect", "inspect", "scroll"]
    assert result.trace.steps[0].expr == "1+1"
    assert result.trace.steps[0].result == 2
    assert result.trace.steps[0].ok is True
    assert result.trace.steps[1].expr == "boom"
    assert result.trace.steps[1].ok is False
    assert result.trace.steps[2].result is None


def test_read_hint_is_appended_to_seed(make_fake_client, monkeypatch):
    monkeypatch.setattr(reader, "inspect", inspect_result)
    client = make_fake_client([fake_response(tool_calls=[finish_call([])])])

    reader.read(
        page(),
        source(),
        10,
        hint="RESCUE CONTEXT",
        client=client,
        llm_cfg=llm_cfg("scrape"),
    )

    seed = client.completions.calls[0]["messages"][1]["content"]
    assert seed.endswith("RESCUE CONTEXT")
    assert "Find the content items" in seed


def test_tool_result_truncates_large_output(make_fake_client, monkeypatch):
    def huge_inspect(expr):
        if "document.body.innerText" in expr:
            return "seed"
        if "anchors" in expr:
            return "{}"
        return "x" * 5000

    monkeypatch.setattr(reader, "inspect", huge_inspect)
    client = make_fake_client(
        [
            fake_response(tool_calls=[fake_tool_call("inspect", {"js_expr": "anything"})]),
            fake_response(tool_calls=[finish_call([])]),
        ]
    )
    reader.read(page(), source(), 10, client=client, llm_cfg=llm_cfg("scrape"))
    tool_messages = [m for m in client.completions.calls[1]["messages"] if m["role"] == "tool"]
    assert "truncated; 5000 chars total" in tool_messages[-1]["content"]
