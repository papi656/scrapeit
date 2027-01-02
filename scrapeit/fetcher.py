"""Deterministic page fetching over CDP. No LLM belongs in this module.

Wraps the browser_harness library, which drives the user's already-logged-in
Chrome. Sessions must stay logged in; a silently expired cookie is the known
failure mode (spec: Failure Handling).
"""

from __future__ import annotations

import re
import time
from dataclasses import dataclass, field
from typing import Any

from browser_harness import helpers as H
from browser_harness.admin import ensure_daemon

# Bounded by design: both validated sources deliver >10 items in the initial
# DOM, so scrolling is a fallback, never the mechanism (spec: Fetcher).
MAX_SCROLLS = 3
SCROLL_DY = 1200
MAX_INSPECT_CHARS = 4000

# Defense-in-depth for LLM-authored DOM probes. This is not a full JS sandbox,
# so use a dedicated browser profile; it rejects the obvious network, storage,
# navigation, and DOM-mutation APIs before they reach the page.
_FORBIDDEN_INSPECT_PATTERNS = tuple(
    re.compile(pattern, re.IGNORECASE)
    for pattern in (
        r"\bfetch\s*\(",
        r"\bXMLHttpRequest\b",
        r"\bWebSocket\b",
        r"\bEventSource\b",
        r"\bsendBeacon\b",
        r"\blocalStorage\b",
        r"\bsessionStorage\b",
        r"\bindexedDB\b",
        r"\bdocument\s*\.\s*cookie\b",
        r"\bwindow\s*\.\s*open\b",
        r"\blocation\b",
        r"\bhistory\s*\.",
        r"\beval\s*\(",
        r"\bFunction\s*\(",
        r"\bimport\s*\(",
        r"\bsetTimeout\b",
        r"\bsetInterval\b",
        r"\brequestAnimationFrame\b",
        r"\bdispatchEvent\b",
        r"\.click\s*\(",
        r"\.submit\s*\(",
        r"\.focus\s*\(",
        r"\.blur\s*\(",
        r"\.remove\s*\(",
        r"\.appendChild\b",
        r"\.insertBefore\b",
        r"\.replaceChild\b",
        r"\.append\s*\(",
        r"\.prepend\s*\(",
        r"\.insertAdjacentHTML\b",
        r"\.innerHTML\b",
        r"\.outerHTML\b",
        r"\.setAttribute\b",
        r"\.removeAttribute\b",
        r"\.style\b",
        r"\bdocument\.write\b",
        r"\bdocument\.execCommand\b",
        r"\bnavigator\.clipboard\b",
        r"\bpostMessage\b",
        r"\bwindow\.close\b",
        r"\bdebugger\b",
        r"\b(?:window|document|globalThis)\s*\[",
        r"\bnew\s+",
    )
)


class FetchError(RuntimeError):
    """The page could not be loaded or read."""


class UnsafeInspectError(ValueError):
    """An LLM-authored inspect expression used a forbidden JS construct."""


@dataclass
class Page:
    """A loaded tab. Carries its own scroll budget."""

    url: str
    target_id: str
    title: str = ""
    scrolls_used: int = 0
    console: list[str] = field(default_factory=list)

    @property
    def scrolls_remaining(self) -> int:
        return max(0, MAX_SCROLLS - self.scrolls_used)


def _close_current_tab_quietly() -> None:
    try:
        tab = H.current_tab()
        target_id = tab.get("targetId")
        if target_id:
            H.close_tab(target_id)
    except Exception:
        pass


def open_page(url: str, settle_seconds: float = 1.0) -> Page:
    """Attach to Chrome, open `url` in a new tab, and wait for it to settle."""
    ensure_daemon()
    H.new_tab(url)
    try:
        H.wait_for_load()
        try:
            H.wait_for_network_idle(timeout=10.0, idle_ms=600)
        except Exception:
            # Network idle is a nicety; a chatty page should not fail the run.
            pass
        time.sleep(settle_seconds)

        tab = H.current_tab()
        info = H.page_info()
        if "dialog" in info:
            raise FetchError(
                f"native dialog open on {url}: {info['dialog']} - "
                "dismiss it in the browser and re-run"
            )
        return Page(
            url=tab.get("url", url), target_id=tab["targetId"], title=info.get("title", "")
        )
    except Exception:
        _close_current_tab_quietly()
        raise


def validate_inspect_expr(expr: str) -> str:
    """Reject obvious side-effecting JavaScript before it reaches the page.

    This is a guardrail, not a sandbox. A dedicated browser profile is still
    the real boundary for untrusted pages.
    """
    if not isinstance(expr, str):
        raise UnsafeInspectError("expression must be a string")
    expr = expr.strip()
    if not expr:
        raise UnsafeInspectError("expression is empty")
    if len(expr) > MAX_INSPECT_CHARS:
        raise UnsafeInspectError(
            f"expression is too long ({len(expr)} chars, max {MAX_INSPECT_CHARS})"
        )
    for pattern in _FORBIDDEN_INSPECT_PATTERNS:
        match = pattern.search(expr)
        if match:
            raise UnsafeInspectError(f"forbidden JS construct: {match.group(0)!r}")
    return expr


def inspect(expr: str) -> Any:
    """Evaluate a guarded read-only JS expression in the attached tab."""
    return H.js(validate_inspect_expr(expr))


def scroll_once(page: Page, dy: int = SCROLL_DY) -> str:
    """Scroll the viewport down by one screen.

    Returns a short human-readable string, because the result is fed straight
    back to the LLM as a tool result. Enforces the budget so the model cannot
    scroll forever.
    """
    if page.scrolls_remaining <= 0:
        return f"scroll budget exhausted ({MAX_SCROLLS} used); call finish with what you have"

    info = H.page_info()
    if "dialog" in info:
        return f"cannot scroll: native dialog open ({info['dialog']})"

    x, y = int(info["w"]) // 2, int(info["h"]) // 2
    H.scroll(x, y, dy=dy)
    page.scrolls_used += 1
    time.sleep(0.8)
    after = H.page_info()
    return (
        f"scrolled down {dy}px; scrollY={after.get('sy')} "
        f"of {after.get('ph')}; {page.scrolls_remaining} scrolls remaining"
    )


def close_page(page: Page) -> None:
    """Close the tab. Never raises - cleanup must not fail a run."""
    try:
        H.close_tab(page.target_id)
    except Exception:
        pass
