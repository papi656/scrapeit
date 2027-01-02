from types import SimpleNamespace

import pytest

from scrapeit import fetcher
from scrapeit.fetcher import (
    FetchError,
    Page,
    UnsafeInspectError,
    close_page,
    inspect,
    open_page,
    scroll_once,
    validate_inspect_expr,
)


class FakeHelpers:
    def __init__(self):
        self.calls = []
        self.page_info_result = {"title": "Example", "w": 800, "h": 600, "sy": 0, "ph": 2000}
        self.page_infos = []
        self.network_idle_error = None
        self.scroll_fail = False

    def new_tab(self, url):
        self.calls.append(("new_tab", url))

    def wait_for_load(self):
        self.calls.append(("wait_for_load",))

    def wait_for_network_idle(self, **kwargs):
        self.calls.append(("wait_for_network_idle", kwargs))
        if self.network_idle_error:
            raise self.network_idle_error

    def current_tab(self):
        return {"url": "https://example.com/loaded", "targetId": "target-1"}

    def page_info(self):
        if self.page_infos:
            item = self.page_infos.pop(0)
            if isinstance(item, Exception):
                raise item
            return item
        return dict(self.page_info_result)

    def scroll(self, *args, **kwargs):
        self.calls.append(("scroll", args, kwargs))

    def close_tab(self, target_id):
        self.calls.append(("close_tab", target_id))

    def js(self, expr):
        self.calls.append(("js", expr))
        return "Example"


@pytest.fixture
def helpers(monkeypatch):
    fake = FakeHelpers()
    monkeypatch.setattr(fetcher, "H", fake)
    monkeypatch.setattr(fetcher, "ensure_daemon", lambda: fake.calls.append(("ensure_daemon",)))
    monkeypatch.setattr(fetcher.time, "sleep", lambda s: fake.calls.append(("sleep", s)))
    return fake


def test_open_page_attaches_and_waits(helpers):
    page = open_page("https://example.com/", settle_seconds=0.5)
    assert page.url == "https://example.com/loaded"
    assert page.target_id == "target-1"
    assert page.title == "Example"

    assert helpers.calls[0] == ("ensure_daemon",)
    assert helpers.calls[1] == ("new_tab", "https://example.com/")
    assert helpers.calls[2] == ("wait_for_load",)
    assert helpers.calls[3] == (
        "wait_for_network_idle",
        {"timeout": 10.0, "idle_ms": 600},
    )
    assert helpers.calls[4] == ("sleep", 0.5)


def test_open_page_ignores_network_idle_failure(helpers):
    helpers.network_idle_error = RuntimeError("chatty page")
    page = open_page("https://example.com/")
    assert page.target_id == "target-1"


def test_open_page_rejects_native_dialog_and_closes_tab(helpers):
    helpers.page_infos = [{"title": "Example", "dialog": "alert"}]
    with pytest.raises(FetchError, match="native dialog open"):
        open_page("https://example.com/")
    assert ("close_tab", "target-1") in helpers.calls


def test_open_page_closes_tab_when_page_info_fails(helpers):
    helpers.page_infos = [RuntimeError("cdp hiccup")]
    with pytest.raises(RuntimeError, match="cdp hiccup"):
        open_page("https://example.com/")
    assert ("close_tab", "target-1") in helpers.calls


def test_scroll_once_increments_budget_and_reports(helpers):
    helpers.page_infos = [
        {"w": 800, "h": 600, "sy": 0, "ph": 2000},
        {"sy": 1200, "ph": 2000},
    ]
    page = Page(url="u", target_id="t")
    result = scroll_once(page)
    assert page.scrolls_used == 1
    assert "scrolled down 1200px" in result
    assert "scrollY=1200 of 2000" in result
    assert "2 scrolls remaining" in result
    assert helpers.calls[-2] == ("scroll", (400, 300), {"dy": 1200})


def test_scroll_once_budget_exhausted(helpers):
    page = Page(url="u", target_id="t", scrolls_used=fetcher.MAX_SCROLLS)
    result = scroll_once(page)
    assert result.startswith("scroll budget exhausted")
    assert page.scrolls_used == fetcher.MAX_SCROLLS
    assert helpers.calls == []


def test_scroll_once_dialog(helpers):
    helpers.page_infos = [{"w": 800, "h": 600, "dialog": "alert"}]
    page = Page(url="u", target_id="t")
    result = scroll_once(page)
    assert result == "cannot scroll: native dialog open (alert)"
    assert page.scrolls_used == 0


def test_close_page_calls_close_tab(helpers):
    page = Page(url="u", target_id="target-9")
    close_page(page)
    assert ("close_tab", "target-9") in helpers.calls


def test_close_page_never_raises(monkeypatch):
    class Broken:
        def close_tab(self, target_id):
            raise RuntimeError("tab already gone")

    monkeypatch.setattr(fetcher, "H", Broken())
    close_page(Page(url="u", target_id="t"))


@pytest.mark.parametrize(
    "expr",
    [
        "fetch('https://evil.example')",
        "localStorage.getItem('token')",
        "document.cookie",
        "window.open('https://x')",
        "el.click()",
        "el.innerHTML = 'x'",
        "document['cookie']",
        "globalThis['fetch']('x')",
        "location.href",
        "setTimeout(() => 1, 10)",
        "new Image()",
    ],
)
def test_inspect_rejects_unsafe_expressions(expr):
    with pytest.raises(UnsafeInspectError):
        validate_inspect_expr(expr)


def test_inspect_allows_read_only_dom_queries(helpers):
    expr = "JSON.stringify(Array.from(document.querySelectorAll('h3')).slice(0,5).map(h=>h.textContent))"
    assert validate_inspect_expr(expr) == expr
    assert validate_inspect_expr("document.title") == "document.title"
    inspect("document.title")
    assert helpers.calls[-1] == ("js", "document.title")


def test_inspect_rejects_empty_and_long_expressions(helpers):
    with pytest.raises(UnsafeInspectError, match="empty"):
        validate_inspect_expr("   ")
    with pytest.raises(UnsafeInspectError, match="too long"):
        validate_inspect_expr("x" * 5000)
