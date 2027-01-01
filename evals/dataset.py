"""Load and validate the extraction eval dataset (JSONL)."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from scrapeit.models import Item

ITEM_FIELDS = {
    "title",
    "url",
    "body",
    "published_at",
    "author",
    "score",
    "comments",
    "extras",
}


class EvalDataError(ValueError):
    """The eval dataset or fixture file is malformed."""


@dataclass(frozen=True)
class EvalCase:
    id: str
    item: Item
    expected: dict[str, Any]
    expect_no_row: bool = False


def file_sha256(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_cases(path: str | Path) -> list[EvalCase]:
    p = Path(path)
    if not p.exists():
        raise EvalDataError(f"eval dataset not found: {p}")

    cases: list[EvalCase] = []
    seen: set[str] = set()
    for line_no, raw_line in enumerate(p.read_text(encoding="utf-8").splitlines(), start=1):
        line = raw_line.strip()
        if not line:
            continue
        where = f"{p}:{line_no}"
        try:
            entry = json.loads(line)
        except json.JSONDecodeError as exc:
            raise EvalDataError(f"{where}: invalid JSON ({exc})") from None
        if not isinstance(entry, dict):
            raise EvalDataError(f"{where}: expected an object")

        case_id = entry.get("id")
        if not isinstance(case_id, str) or not case_id:
            raise EvalDataError(f"{where}: 'id' must be a non-empty string")
        if case_id in seen:
            raise EvalDataError(f"{where}: duplicate case id {case_id!r}")
        seen.add(case_id)

        item_raw = entry.get("item")
        if not isinstance(item_raw, dict):
            raise EvalDataError(f"{where}: 'item' must be an object")
        unknown = set(item_raw) - ITEM_FIELDS
        if unknown:
            raise EvalDataError(f"{where}: unknown item fields: {sorted(unknown)}")
        for required in ("title", "url"):
            if not item_raw.get(required):
                raise EvalDataError(f"{where}: item is missing {required!r}")

        expected = entry.get("expected", {})
        if expected is None:
            expected = {}
        if not isinstance(expected, dict):
            raise EvalDataError(f"{where}: 'expected' must be an object")

        expect_no_row = bool(entry.get("expect_no_row", False))
        if expect_no_row and expected:
            raise EvalDataError(f"{where}: expect_no_row cases must have an empty 'expected'")

        cases.append(
            EvalCase(
                id=case_id,
                item=Item(
                    title=str(item_raw["title"]),
                    url=str(item_raw["url"]),
                    body=str(item_raw.get("body") or ""),
                    published_at=item_raw.get("published_at"),
                    author=item_raw.get("author"),
                    score=item_raw.get("score"),
                    comments=item_raw.get("comments"),
                    extras=item_raw.get("extras") or {},
                ),
                expected=expected,
                expect_no_row=expect_no_row,
            )
        )

    if not cases:
        raise EvalDataError(f"eval dataset is empty: {p}")
    return cases
