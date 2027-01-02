import json

import pytest

from conftest import fake_response, fake_tool_call, llm_cfg
from scrapeit import reader as reader_module
from scrapeit import replay
from scrapeit.fetcher import MAX_SCROLLS, Page
from scrapeit.models import Item, Source
from scrapeit.recipe import Recipe, load_recipe, save_recipe
from scrapeit.reader import ReadResult
from scrapeit.trace import Trace


def source():
    return Source(
        id="test:source",
        url="https://example.com/",
        sort_urls={"latest": "https://example.com/latest"},
    )


def page(url="https://example.com/latest"):
    return Page(url=url, target_id="t", title="Feed")


def sample_items():
    return [
        Item(title="A", url="https://example.com/1", body="one", score=3),
        Item(title="B", url="https://example.com/2", body="two", score=4),
    ]


def sample_groups():
    return [
        {"title": "A", "url": "https://example.com/1", "body": "one", "score": 3},
        {"title": "B", "url": "https://example.com/2", "body": "two", "score": 4},
    ]


def recipe(**overrides):
    values = dict(
        source_id="test:source",
        sort="latest",
        steps=[],
        expr="JSON.stringify(GROUPS)",
        path=[],
        field_map={"title": "title", "url": "url", "body": "body", "score": "score"},
        min_count=1,
        observed_count=2,
    )
    values.update(overrides)
    return Recipe(**values)


def trace_returning(groups, expr="JSON.stringify(GROUPS)"):
    trace = Trace()
    trace.inspect(expr, json.dumps(groups))
    return trace


def fake_inspect_patches(monkeypatch, *, result=None, error=None, scroll_message="scrolled down 1200px"):
    calls = []

    def fake_inspect(expr):
        calls.append(("inspect", expr))
        if error is not None:
            raise error
        return json.dumps(result if result is not None else {}) if not isinstance(result, str) else result

    def fake_scroll(page_obj):
        calls.append(("scroll",))
        page_obj.scrolls_used += 1
        return scroll_message

    monkeypatch.setattr(replay.fetcher_module, "inspect", fake_inspect)
    monkeypatch.setattr(replay.fetcher_module, "scroll_once", fake_scroll)
    return calls


# --------------------------------------------------------------------------- #
# replay()
# --------------------------------------------------------------------------- #


def test_replay_extracts_items_with_no_llm(monkeypatch):
    calls = fake_inspect_patches(monkeypatch, result=sample_groups())
    p = page()
    result = replay.replay(p, recipe(), 10)

    assert [i.title for i in result.items] == ["A", "B"]
    assert result.items[0].score == 3
    assert result.turns == 0
    assert result.llm_calls == 0
    assert result.tokens == 0
    assert calls == [("inspect", "JSON.stringify(GROUPS)")]


def test_replay_executes_scroll_steps_before_extract(monkeypatch):
    calls = fake_inspect_patches(monkeypatch, result=sample_groups())
    p = page()
    replay.replay(p, recipe(steps=[{"op": "scroll"}, {"op": "scroll"}]), 10)
    assert calls == [
        ("scroll",),
        ("scroll",),
        ("inspect", "JSON.stringify(GROUPS)"),
    ]
    assert p.scrolls_used == 2


def test_replay_applies_count_cap(monkeypatch):
    fake_inspect_patches(monkeypatch, result=sample_groups())
    result = replay.replay(page(), recipe(), 1)
    assert [i.title for i in result.items] == ["A"]


def test_replay_fails_on_scroll_problem(monkeypatch):
    fake_inspect_patches(monkeypatch, result=sample_groups(), scroll_message="cannot scroll: dialog")
    with pytest.raises(replay.ReplayFailed, match="step 0: cannot scroll"):
        replay.replay(page(), recipe(steps=[{"op": "scroll"}]), 10)


def test_replay_fails_when_scroll_budget_is_gone(monkeypatch):
    fake_inspect_patches(monkeypatch, result=sample_groups())
    p = Page(url="u", target_id="t", scrolls_used=MAX_SCROLLS)
    with pytest.raises(replay.ReplayFailed, match="scroll budget exhausted"):
        replay.replay(p, recipe(steps=[{"op": "scroll"}]), 10)


def test_replay_fails_on_unknown_step(monkeypatch):
    fake_inspect_patches(monkeypatch, result=sample_groups())
    with pytest.raises(replay.ReplayFailed, match="unsupported step 'click'"):
        replay.replay(page(), recipe(steps=[{"op": "click"}]), 10)


def test_replay_fails_when_inspect_raises(monkeypatch):
    fake_inspect_patches(monkeypatch, error=RuntimeError("tab crashed"))
    with pytest.raises(replay.ReplayFailed, match="extract: RuntimeError: tab crashed"):
        replay.replay(page(), recipe(), 10)


def test_replay_fails_on_non_json_or_empty_groups(monkeypatch):
    fake_inspect_patches(monkeypatch, result="not json")
    with pytest.raises(replay.ReplayFailed, match="found 0 groups"):
        replay.replay(page(), recipe(), 10)

    fake_inspect_patches(monkeypatch, result=[])
    with pytest.raises(replay.ReplayFailed, match="found 0 groups"):
        replay.replay(page(), recipe(), 10)


def test_replay_fails_when_required_fields_missing_on_majority(monkeypatch):
    groups = [
        {"title": "", "url": ""},
        {"title": "", "url": ""},
        {"title": "A", "url": "https://example.com/1"},
    ]
    fake_inspect_patches(monkeypatch, result=groups)
    with pytest.raises(replay.ReplayFailed, match="title/url missing on 2/3 groups"):
        replay.replay(page(), recipe(min_count=1), 10)


def test_replay_unwraps_wrapper_path(monkeypatch):
    fake_inspect_patches(monkeypatch, result={"items": sample_groups()})
    result = replay.replay(page(), recipe(path=["items"]), 10)
    assert len(result.items) == 2


# --------------------------------------------------------------------------- #
# read_stage()
# --------------------------------------------------------------------------- #


def make_read_fn(result, calls=None):
    def read_fn(page_obj, src, count_cap, hint=None):
        if calls is not None:
            calls.append({"hint": hint, "page": page_obj})
        return result

    return read_fn


def explore_result(trace=None):
    return ReadResult(
        items=sample_items(),
        turns=3,
        llm_calls=3,
        tokens=42,
        trace=trace if trace is not None else trace_returning(sample_groups()),
    )


def test_stage_without_recipe_explores_and_learns(tmp_path):
    seen = {}

    def read_fn(page_obj, src, count_cap, hint=None):
        seen["hint"] = hint
        return explore_result()

    outcome = replay.read_stage(
        page(),
        source(),
        "latest",
        10,
        recipes_dir=tmp_path,
        read_fn=read_fn,
        open_page=lambda url: (_ for _ in ()).throw(AssertionError("no reopen")),
        close_page=lambda p: (_ for _ in ()).throw(AssertionError("no close")),
    )

    assert outcome.mode == "explore"
    assert outcome.recipe_written is True
    assert seen["hint"] is None
    assert outcome.result.items == sample_items()
    saved = load_recipe("test:source", "latest", tmp_path)
    assert saved is not None
    assert saved.expr == "JSON.stringify(GROUPS)"
    assert saved.observed_count == 2


def test_stage_with_recipe_replays_without_llm(tmp_path, monkeypatch):
    save_recipe(recipe(), tmp_path)
    fake_inspect_patches(monkeypatch, result=sample_groups())

    def read_fn(*args, **kwargs):
        raise AssertionError("LLM must not be called on a successful replay")

    outcome = replay.read_stage(
        page(),
        source(),
        "latest",
        10,
        recipes_dir=tmp_path,
        read_fn=read_fn,
    )
    assert outcome.mode == "replay"
    assert outcome.recipe_written is False
    assert [i.title for i in outcome.result.items] == ["A", "B"]
    assert outcome.result.llm_calls == 0


def test_stage_replay_failure_hands_off_to_llm_on_fresh_page(tmp_path, monkeypatch):
    save_recipe(recipe(expr="OLD_EXPR"), tmp_path)
    fake_inspect_patches(monkeypatch, result="not json")

    events = []
    fresh = page("https://example.com/latest")
    fresh.target_id = "fresh"
    hint_box = {}

    def read_fn(page_obj, src, count_cap, hint=None):
        events.append(("read", page_obj.target_id))
        hint_box["hint"] = hint
        return explore_result()

    def opener(url):
        events.append(("open", url))
        return fresh

    def closer(p):
        events.append(("close", p.target_id))

    outcome = replay.read_stage(
        page(),
        source(),
        "latest",
        10,
        recipes_dir=tmp_path,
        read_fn=read_fn,
        open_page=opener,
        close_page=closer,
    )

    assert outcome.mode == "rescue"
    assert outcome.page is fresh
    assert outcome.recipe_written is True
    assert events == [
        ("open", "https://example.com/latest"),
        ("close", "t"),
        ("read", "fresh"),
    ]
    hint = hint_box["hint"]
    assert "SAVED RECIPE" in hint
    assert "OLD_EXPR" in hint
    assert "found 0 groups" in hint
    # Rescue replaced the broken recipe with the one learned from the trace.
    saved = load_recipe("test:source", "latest", tmp_path)
    assert saved is not None
    assert saved.expr == "JSON.stringify(GROUPS)"


def test_stage_replay_failure_tolerates_reload_failure(tmp_path, monkeypatch):
    save_recipe(recipe(), tmp_path)
    fake_inspect_patches(monkeypatch, result="not json")
    hint_box = {}

    def read_fn(page_obj, src, count_cap, hint=None):
        hint_box["hint"] = hint
        return explore_result(trace=Trace())

    def opener(url):
        raise RuntimeError("chrome gone")

    p = page()
    outcome = replay.read_stage(
        p,
        source(),
        "latest",
        10,
        recipes_dir=tmp_path,
        read_fn=read_fn,
        open_page=opener,
        close_page=lambda page_obj: (_ for _ in ()).throw(AssertionError("should not close")),
    )
    assert outcome.mode == "rescue"
    assert outcome.page is p
    assert outcome.recipe_written is False
    assert hint_box["hint"] is not None
    # The stale recipe stays on disk: the site may just be temporarily broken.
    assert load_recipe("test:source", "latest", tmp_path) is not None


def test_stage_rescue_failure_closes_fresh_page_and_reraises(tmp_path, monkeypatch):
    save_recipe(recipe(), tmp_path)
    fake_inspect_patches(monkeypatch, result="not json")
    fresh = page()
    fresh.target_id = "fresh"
    closed = []

    def read_fn(*args, **kwargs):
        raise replay.reader_module.ReadError("boom")

    with pytest.raises(replay.reader_module.ReadError):
        replay.read_stage(
            page(),
            source(),
            "latest",
            10,
            recipes_dir=tmp_path,
            read_fn=read_fn,
            open_page=lambda url: fresh,
            close_page=lambda p: closed.append(p.target_id),
        )
    assert closed == ["t", "fresh"]


def test_stage_no_replay_ignores_existing_recipe_but_still_learns(tmp_path, monkeypatch):
    save_recipe(recipe(), tmp_path)
    fake_inspect_patches(monkeypatch, result=sample_groups())
    outcome = replay.read_stage(
        page(),
        source(),
        "latest",
        10,
        use_replay=False,
        recipes_dir=tmp_path,
        read_fn=make_read_fn(explore_result()),
    )
    assert outcome.mode == "explore"
    assert outcome.recipe_written is True


def test_recorded_recipe_replays_on_second_run(tmp_path, monkeypatch, make_fake_client):
    payload = json.dumps(sample_groups())
    monkeypatch.setattr(reader_module, "inspect", lambda expr: payload)
    monkeypatch.setattr(replay.fetcher_module, "inspect", lambda expr: payload)

    client = make_fake_client(
        [
            fake_response(tool_calls=[fake_tool_call("inspect", {"js_expr": "FIND_ITEMS"})]),
            fake_response(
                tool_calls=[
                    fake_tool_call(
                        "finish", {"items": [i.to_dict() for i in sample_items()]}
                    )
                ],
                total_tokens=50,
            ),
        ]
    )

    def llm_read(page_obj, src, count_cap, hint=None):
        return reader_module.read(
            page_obj, src, count_cap, client=client, llm_cfg=llm_cfg("scrape"), hint=hint
        )

    first = replay.read_stage(
        page(), source(), "latest", 10, recipes_dir=tmp_path, read_fn=llm_read
    )
    assert first.mode == "explore"
    assert first.recipe_written is True
    assert first.result.llm_calls == 2
    assert [i.title for i in first.result.items] == ["A", "B"]

    def no_llm(*args, **kwargs):
        raise AssertionError("second run must not call the LLM")

    second = replay.read_stage(
        page(), source(), "latest", 10, recipes_dir=tmp_path, read_fn=no_llm
    )
    assert second.mode == "replay"
    assert second.recipe_written is False
    assert second.result.llm_calls == 0
    assert second.result.turns == 0
    assert [i.title for i in second.result.items] == ["A", "B"]
    assert [i.score for i in second.result.items] == [3, 4]


def test_stage_does_not_save_recipe_for_unreplayable_exploration(tmp_path):
    bad_trace = trace_returning([{"title": "Other", "url": "https://example.com/other"}])
    outcome = replay.read_stage(
        page(),
        source(),
        "latest",
        10,
        recipes_dir=tmp_path,
        read_fn=make_read_fn(explore_result(trace=bad_trace)),
    )
    assert outcome.mode == "explore"
    assert outcome.recipe_written is False
    assert load_recipe("test:source", "latest", tmp_path) is None
