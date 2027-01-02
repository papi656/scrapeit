from scrapeit.models import Item, RunRecord, Source


def test_item_to_dict_contains_all_fields():
    item = Item(title="T", url="https://example.com/t", body="B", score=3)
    assert item.to_dict() == {
        "title": "T",
        "url": "https://example.com/t",
        "body": "B",
        "published_at": None,
        "author": None,
        "score": 3,
        "comments": None,
        "extras": {},
    }


def test_run_record_to_dict_contains_metrics():
    record = RunRecord(
        source_id="src",
        started_at="2026-01-01T00:00:00+00:00",
        mode="explore",
        sort="latest",
        count_cap=10,
        items_returned=2,
        turns=3,
        tokens=42,
        error="boom",
    )
    data = record.to_dict()
    assert data["source_id"] == "src"
    assert data["items_returned"] == 2
    assert data["turns"] == 3
    assert data["tokens"] == 42
    assert data["error"] == "boom"


def test_source_url_for_sort():
    src = Source(
        id="s",
        url="https://example.com/",
        sort_urls={"latest": "https://example.com/new", "hottest": "https://example.com/hot"},
    )
    assert src.url_for_sort("latest") == "https://example.com/new"
    assert src.url_for_sort("hottest") == "https://example.com/hot"


def test_source_without_sort_urls_uses_base_url():
    src = Source(id="s", url="https://example.com/")
    assert src.url_for_sort("latest") == "https://example.com/"
    assert src.url_for_sort("hottest") == "https://example.com/"


def test_source_unknown_sort_raises():
    src = Source(id="s", url="https://example.com/", sort_urls={"latest": "https://example.com/new"})
    try:
        src.url_for_sort("hottest")
    except KeyError as exc:
        assert "no URL for sort 'hottest'" in str(exc)
    else:
        raise AssertionError("expected KeyError")
