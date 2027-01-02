import json

import pytest

from scrapeit.models import Item
from scrapeit.recipe import (
    Recipe,
    derive_recipe,
    groups_from_result,
    items_from_groups,
    load_recipe,
    recipe_path,
    save_recipe,
)
from scrapeit.trace import Trace


def item(title, url, **overrides):
    values = dict(title=title, url=url)
    values.update(overrides)
    return Item(**values)


def trace_with(expr, result, *, ok=True):
    trace = Trace()
    trace.inspect(expr, result, ok=ok)
    return trace


def test_derive_recipe_from_canonical_keys():
    groups = [
        {"title": "A", "url": "https://example.com/1", "score": 3},
        {"title": "B", "url": "https://example.com/2", "score": 4},
    ]
    items = [
        item("A", "https://example.com/1", score=3),
        item("B", "https://example.com/2", score=4),
    ]
    recipe = derive_recipe(trace_with("EXPR", json.dumps(groups)), items, "src", "latest")

    assert recipe is not None
    assert recipe.source_id == "src"
    assert recipe.sort == "latest"
    assert recipe.expr == "EXPR"
    assert recipe.path == []
    assert recipe.field_map["title"] == "title"
    assert recipe.field_map["url"] == "url"
    assert recipe.field_map["score"] == "score"
    assert recipe.steps == []
    assert recipe.observed_count == 2
    assert recipe.min_count == 1


def test_derive_recipe_maps_noncanonical_keys_by_value():
    groups = [
        {"h": "A", "link": "https://example.com/1", "ups": 3},
        {"h": "B", "link": "https://example.com/2", "ups": 4},
    ]
    items = [
        item("A", "https://example.com/1", score=3),
        item("B", "https://example.com/2", score=4),
    ]
    recipe = derive_recipe(trace_with("X", json.dumps(groups)), items, "s", "latest")
    assert recipe is not None
    assert recipe.field_map == {"title": "h", "url": "link", "score": "ups"}


def test_derive_recipe_accepts_wrapper_object_and_records_path():
    payload = {"count": 1, "items": [{"title": "A", "url": "https://example.com/1"}]}
    recipe = derive_recipe(
        trace_with("X", json.dumps(payload)),
        [item("A", "https://example.com/1")],
        "s",
        "latest",
    )
    assert recipe is not None
    assert recipe.path == ["items"]


def test_derive_recipe_handles_list_groups_with_index_keys():
    groups = [["A", "https://example.com/1"], ["B", "https://example.com/2"]]
    items = [item("A", "https://example.com/1"), item("B", "https://example.com/2")]
    recipe = derive_recipe(trace_with("X", json.dumps(groups)), items, "s", "latest")
    assert recipe is not None
    assert recipe.field_map == {"title": "0", "url": "1"}


def test_derive_recipe_accepts_raw_list_result():
    groups = [{"title": "A", "url": "https://example.com/1"}]
    recipe = derive_recipe(
        trace_with("X", groups), [item("A", "https://example.com/1")], "s", "latest"
    )
    assert recipe is not None


def test_derive_recipe_records_scrolls_before_chosen_inspect():
    groups = [{"title": "A", "url": "https://example.com/1"}]
    trace = Trace()
    trace.scroll()
    trace.inspect("X", json.dumps(groups))
    trace.scroll()
    recipe = derive_recipe(trace, [item("A", "https://example.com/1")], "s", "latest")
    assert recipe is not None
    assert recipe.steps == [{"op": "scroll"}]


def test_derive_recipe_prefers_later_matching_inspect():
    groups = [{"title": "A", "url": "https://example.com/1"}]
    trace = Trace()
    trace.inspect("FIRST", json.dumps(groups))
    trace.inspect("SECOND", json.dumps(groups))
    recipe = derive_recipe(trace, [item("A", "https://example.com/1")], "s", "latest")
    assert recipe is not None
    assert recipe.expr == "SECOND"


def test_derive_recipe_ignores_failed_inspect():
    groups = [{"title": "A", "url": "https://example.com/1"}]
    trace = Trace()
    trace.inspect("BROKEN", json.dumps(groups), ok=False)
    assert derive_recipe(trace, [item("A", "https://example.com/1")], "s", "latest") is None


def test_derive_recipe_rejects_mismatched_output():
    groups = [{"title": "Other", "url": "https://example.com/other"}]
    recipe = derive_recipe(
        trace_with("X", json.dumps(groups)),
        [item("A", "https://example.com/1")],
        "s",
        "latest",
    )
    assert recipe is None


def test_derive_recipe_rejects_partial_match_below_threshold():
    groups = [{"title": "A", "url": "https://example.com/1"}]
    items = [
        item("A", "https://example.com/1"),
        item("B", "https://example.com/2"),
        item("C", "https://example.com/3"),
    ]
    assert derive_recipe(trace_with("X", json.dumps(groups)), items, "s", "latest") is None


def test_derive_recipe_ignores_non_json_and_empty_inputs():
    assert derive_recipe(trace_with("X", "not json"), [item("A", "u")], "s", "latest") is None
    assert derive_recipe(trace_with("X", '{"title":"A"}'), [item("A", "u")], "s", "latest") is None
    assert derive_recipe(None, [item("A", "u")], "s", "latest") is None
    assert derive_recipe(trace_with("X", "[]"), [], "s", "latest") is None


def recipe():
    return Recipe(
        source_id="src",
        sort="latest",
        steps=[{"op": "scroll"}],
        expr="JSON.stringify([...])",
        path=["items"],
        field_map={"title": "t", "url": "u"},
        min_count=1,
        observed_count=5,
        created_at="2026-01-01T00:00:00+00:00",
    )


def test_recipe_roundtrip_through_disk(tmp_path):
    path = save_recipe(recipe(), tmp_path)
    assert path == recipe_path("src", "latest", tmp_path)
    loaded = load_recipe("src", "latest", tmp_path)
    assert loaded == recipe()


def test_load_recipe_missing_corrupt_or_wrong_source(tmp_path):
    assert load_recipe("src", "latest", tmp_path) is None

    recipe_path("src", "latest", tmp_path).write_text("{not json")
    assert load_recipe("src", "latest", tmp_path) is None

    save_recipe(recipe(), tmp_path)
    assert load_recipe("other", "latest", tmp_path) is None
    assert load_recipe("src", "hottest", tmp_path) is None


def test_recipe_from_dict_validates_shape():
    with pytest.raises(ValueError):
        Recipe.from_dict([])
    with pytest.raises(ValueError):
        Recipe.from_dict({"extract": {"expr": ""}})
    with pytest.raises(ValueError):
        Recipe.from_dict({"extract": {"expr": "X", "field_map": {"title": "t"}}})
    with pytest.raises(ValueError):
        Recipe.from_dict(
            {"extract": {"expr": "X", "field_map": {"title": "t", "url": "u"}}, "min_count": 0}
        )


def test_groups_from_result_unwraps_path():
    raw = json.dumps({"data": {"items": [{"title": "A"}, "junk"]}})
    assert groups_from_result(raw, ["data", "items"]) == [{"title": "A"}]
    assert groups_from_result(raw, ["missing"]) == []
    assert groups_from_result("not json", []) == []
    assert groups_from_result(json.dumps({"a": 1}), []) == []


def test_items_from_groups_coerces_and_drops_invalid():
    groups = [
        {"t": "A", "u": "https://example.com/1", "s": "12"},
        {"t": "", "u": "https://example.com/2", "s": 1},
        {"t": "B", "u": "https://example.com/3", "s": "not-a-number"},
    ]
    items, total, with_required = items_from_groups(
        groups, {"title": "t", "url": "u", "score": "s"}
    )
    assert total == 3
    assert with_required == 2
    assert [i.title for i in items] == ["A", "B"]
    assert items[0].score == 12
    assert items[0].body == ""
    assert items[0].author is None
    assert items[1].score is None
