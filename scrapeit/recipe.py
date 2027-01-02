"""Learned recipes: deterministic replays derived from real exploration traces.

A recipe is never authored by an LLM from memory. It is derived from the trace
of a successful exploration, and only keeps an extractor whose recorded output
actually contained the items the LLM finished with:

    {
      "version": 1,
      "source_id": "reddit:r/Example",
      "sort": "latest",
      "created_at": "...",
      "steps": [{"op": "scroll"}],
      "extract": {
        "expr": "JSON.stringify([...])",   # exact JS the exploration ran
        "path": ["items"],                 # how to unwrap the parsed result
        "field_map": {"title": "t", "url": "link"}
      },
      "min_count": 1,
      "observed_count": 12
    }

No CSS selector or class name is invented here: the expression is whatever
worked during exploration, and it is re-validated by the same inspect guard on
replay. Field keys are discovered by matching values, so a model that emitted
``{"t": ..., "link": ...}`` is replayable without renaming its keys.
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .models import Item
from .trace import Trace

RECIPES_DIR = Path("recipes")
VERSION = 1

# Fields a recipe tries to recover from an extractor result. `title` and `url`
# are required; the rest stay null when the exploration did not populate them.
ITEM_FIELDS = ("title", "url", "body", "published_at", "author", "score", "comments")

# Fraction of the LLM's items a candidate extractor must reproduce to be kept.
MIN_MATCH = 0.8


def _slug(source_id: str) -> str:
    slug = source_id.replace("/", "_").replace(":", "__")
    return re.sub(r"[^A-Za-z0-9._-]", "_", slug)


def recipe_path(source_id: str, sort: str, directory: str | Path = RECIPES_DIR) -> Path:
    return Path(directory) / f"{_slug(source_id)}__{sort}.json"


@dataclass
class Recipe:
    source_id: str
    sort: str
    steps: list[dict[str, Any]] = field(default_factory=list)
    expr: str = ""
    path: list[str] = field(default_factory=list)
    field_map: dict[str, str] = field(default_factory=dict)
    min_count: int = 1
    observed_count: int = 0
    version: int = VERSION
    created_at: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "version": self.version,
            "source_id": self.source_id,
            "sort": self.sort,
            "created_at": self.created_at,
            "steps": self.steps,
            "extract": {
                "expr": self.expr,
                "path": self.path,
                "field_map": self.field_map,
            },
            "min_count": self.min_count,
            "observed_count": self.observed_count,
        }

    @classmethod
    def from_dict(cls, raw: Any) -> "Recipe":
        if not isinstance(raw, dict):
            raise ValueError("recipe must be an object")
        extract = raw.get("extract")
        if not isinstance(extract, dict):
            raise ValueError("recipe is missing 'extract'")
        expr = extract.get("expr")
        if not isinstance(expr, str) or not expr.strip():
            raise ValueError("recipe extract.expr must be a non-empty string")
        steps = raw.get("steps") or []
        if not isinstance(steps, list):
            raise ValueError("recipe steps must be a list")
        path = extract.get("path") or []
        if not isinstance(path, list) or not all(isinstance(p, str) for p in path):
            raise ValueError("recipe extract.path must be a list of strings")
        field_map = extract.get("field_map")
        if not isinstance(field_map, dict):
            raise ValueError("recipe extract.field_map must be an object")
        if "title" not in field_map or "url" not in field_map:
            raise ValueError("recipe field_map must map title and url")
        min_count = raw.get("min_count", 1)
        if not isinstance(min_count, int) or isinstance(min_count, bool) or min_count < 1:
            raise ValueError("recipe min_count must be a positive integer")
        return cls(
            source_id=str(raw.get("source_id") or ""),
            sort=str(raw.get("sort") or ""),
            steps=steps,
            expr=expr,
            path=path,
            field_map={str(k): str(v) for k, v in field_map.items()},
            min_count=min_count,
            observed_count=int(raw.get("observed_count") or 0),
            version=int(raw.get("version") or 0),
            created_at=str(raw.get("created_at") or ""),
        )


def load_recipe(
    source_id: str, sort: str, directory: str | Path = RECIPES_DIR
) -> Recipe | None:
    """Load the recipe for a source+sort. Any breakage means "no recipe"."""
    path = recipe_path(source_id, sort, directory)
    try:
        recipe = Recipe.from_dict(json.loads(path.read_text()))
    except (OSError, ValueError, TypeError):
        return None
    if recipe.version != VERSION:
        return None
    if recipe.source_id != source_id or recipe.sort != sort:
        return None
    return recipe


def save_recipe(recipe: Recipe, directory: str | Path = RECIPES_DIR) -> Path:
    path = recipe_path(recipe.source_id, recipe.sort, directory)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(recipe.to_dict(), indent=2, ensure_ascii=False))
    return path


# --------------------------------------------------------------------------- #
# Deriving a recipe from an exploration trace
# --------------------------------------------------------------------------- #


def _norm(value: Any) -> str:
    """Compare values by their visible text, ignoring spacing differences."""
    if value is None:
        return ""
    return " ".join(str(value).split())


def parse_result(result: Any) -> Any:
    """Turn an inspect result into Python data when it carries JSON."""
    if isinstance(result, str):
        text = result.strip()
        if not text:
            return None
        try:
            return json.loads(text)
        except (json.JSONDecodeError, ValueError):
            return None
    return result


def _group_lists(parsed: Any) -> list[tuple[list[Any], list[str]]]:
    """Find list-of-group candidates in a parsed inspect result."""
    out: list[tuple[list[Any], list[str]]] = []
    if isinstance(parsed, list):
        if parsed and all(isinstance(g, (dict, list)) for g in parsed):
            out.append((parsed, []))
        return out
    if isinstance(parsed, dict):
        for key, value in parsed.items():
            if (
                isinstance(value, list)
                and value
                and all(isinstance(g, (dict, list)) for g in value)
            ):
                out.append((value, [key]))
    return out


def _keys_of(groups: list[Any]) -> list[str]:
    if isinstance(groups[0], dict):
        keys: list[str] = []
        for group in groups:
            if isinstance(group, dict):
                for key in group:
                    if str(key) not in keys:
                        keys.append(str(key))
        return keys
    width = max((len(g) for g in groups if isinstance(g, (list, tuple))), default=0)
    return [str(i) for i in range(width)]


def _get(group: Any, key: Any) -> Any:
    """Read a mapped key out of a dict group or an index out of a list group."""
    if isinstance(group, dict):
        if key in group:
            return group[key]
        return group.get(str(key))
    if isinstance(group, (list, tuple)):
        try:
            index = int(key)
        except (TypeError, ValueError):
            return None
        return group[index] if 0 <= index < len(group) else None
    return None


def _map_fields(groups: list[Any], items: list[Item]) -> dict[str, str] | None:
    """Discover which group key carries which Item field, by value matching."""
    keys = _keys_of(groups)
    if not keys:
        return None
    mapping: dict[str, str] = {}
    used: set[str] = set()
    for field_name in ITEM_FIELDS:
        wanted = {_norm(getattr(item, field_name)) for item in items}
        wanted.discard("")
        if not wanted:
            continue
        best_key: str | None = None
        best_score = 0.0
        for key in keys:
            if key in used:
                continue
            available = {_norm(_get(group, key)) for group in groups}
            available.discard("")
            if not available:
                continue
            score = sum(1 for value in wanted if value in available) / len(wanted)
            if score > best_score:
                best_key, best_score = key, score
        if best_key is not None and best_score >= MIN_MATCH:
            mapping[field_name] = best_key
            used.add(best_key)
    if "title" not in mapping or "url" not in mapping:
        return None
    return mapping


def _count_matched(groups: list[Any], items: list[Item], mapping: dict[str, str]) -> int:
    pairs: set[tuple[str, str]] = set()
    for group in groups:
        pair = (_norm(_get(group, mapping["title"])), _norm(_get(group, mapping["url"])))
        if pair[0] and pair[1]:
            pairs.add(pair)
    return sum(
        1
        for item in items
        if item.title
        and item.url
        and (_norm(item.title), _norm(item.url)) in pairs
    )


@dataclass
class _Candidate:
    expr: str
    path: list[str]
    field_map: dict[str, str]
    steps: list[dict[str, Any]]
    matched: int


def derive_recipe(
    trace: Trace | None,
    items: list[Item],
    source_id: str,
    sort: str,
) -> Recipe | None:
    """Extract a replayable recipe from a successful exploration trace.

    A candidate is an ``inspect`` step whose recorded output, parsed as a list
    of groups, reproduces at least ``MIN_MATCH`` of the finished items with
    both title and url. Scrolls that happened before that step are recorded;
    probes that saw nothing useful are dropped. Returns ``None`` when no
    recorded expression meets the bar -- guessing a recipe is worse than not
    having one.
    """
    if trace is None or not items:
        return None
    required = max(1, math.ceil(MIN_MATCH * len(items)))
    best: _Candidate | None = None
    scrolls_before = 0
    for step in trace.steps:
        if step.op == "scroll":
            scrolls_before += 1
            continue
        if step.op != "inspect" or not step.ok or not step.expr:
            continue
        parsed = parse_result(step.result)
        if parsed is None:
            continue
        for groups, path in _group_lists(parsed):
            mapping = _map_fields(groups, items)
            if mapping is None:
                continue
            matched = _count_matched(groups, items, mapping)
            if matched < required:
                continue
            candidate = _Candidate(
                expr=step.expr,
                path=path,
                field_map=mapping,
                steps=[{"op": "scroll"}] * scrolls_before,
                matched=matched,
            )
            # Later candidates win ties: a model that refined its query last
            # usually produced the most complete expression.
            if best is None or candidate.matched >= best.matched:
                best = candidate
    if best is None:
        return None
    return Recipe(
        source_id=source_id,
        sort=sort,
        steps=best.steps,
        expr=best.expr,
        path=best.path,
        field_map=best.field_map,
        min_count=1,
        observed_count=len(items),
        created_at=datetime.now(timezone.utc).isoformat(),
    )


def groups_from_result(result: Any, path: list[str]) -> list[Any]:
    """Parse an inspect result and unwrap ``path`` to a list of groups."""
    parsed = parse_result(result)
    for key in path or []:
        if isinstance(parsed, dict) and key in parsed:
            parsed = parsed[key]
        else:
            return []
    if not isinstance(parsed, list):
        return []
    return [group for group in parsed if isinstance(group, (dict, list))]


def _to_int(value: Any) -> int | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _to_text(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    return text or None


def items_from_groups(
    groups: list[Any], field_map: dict[str, str]
) -> tuple[list[Item], int, int]:
    """Map extractor groups to Items.

    Returns ``(items, total_groups, groups_with_required_fields)``. Groups
    missing title or url are dropped rather than guessed.
    """
    items: list[Item] = []
    with_required = 0
    for group in groups:

        def field(name: str) -> Any:
            key = field_map.get(name)
            return _get(group, key) if key is not None else None

        title = _to_text(field("title"))
        url = _to_text(field("url"))
        if not (title and url):
            continue
        with_required += 1
        items.append(
            Item(
                title=title,
                url=url,
                body=_to_text(field("body")) or "",
                published_at=_to_text(field("published_at")),
                author=_to_text(field("author")),
                score=_to_int(field("score")),
                comments=_to_int(field("comments")),
            )
        )
    return items, len(groups), with_required
