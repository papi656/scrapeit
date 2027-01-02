"""Record the browsing steps taken during one LLM exploration.

A trace is the ordered list of deterministic operations the reader actually
performed: read-only ``inspect`` probes and ``scroll`` calls. It is the raw
material a recipe is derived from (see :mod:`scrapeit.recipe`). This module is
inert -- no LLM, no browser, no I/O.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class Step:
    """One operation performed while exploring a page."""

    op: str  # "inspect" | "scroll"
    expr: str | None = None
    result: Any = None  # raw value returned by inspect; never serialised
    ok: bool = True

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {"op": self.op, "ok": self.ok}
        if self.expr is not None:
            out["expr"] = self.expr
        return out


@dataclass
class Trace:
    steps: list[Step] = field(default_factory=list)

    def inspect(self, expr: str, result: Any = None, *, ok: bool = True) -> None:
        self.steps.append(Step("inspect", expr=expr, result=result, ok=ok))

    def scroll(self) -> None:
        self.steps.append(Step("scroll"))

    def to_list(self) -> list[dict[str, Any]]:
        return [step.to_dict() for step in self.steps]
