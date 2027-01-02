"""Deterministic replay of a learned recipe, with LLM rescue.

``read_stage`` is what the runner calls in place of ``reader.read``:

    recipe exists  ->  replay(page, recipe, count_cap)        # zero LLM calls
    no recipe      ->  reader.read(...)                       # explore
    replay fails   ->  reload, reader.read(..., hint=...)     # LLM jumps in

Every successful exploration or rescue is mined for a recipe (see
:mod:`scrapeit.recipe`) and written to ``recipes/`` for the next run. A replay
failure is never silent: it is reported in the run record, the LLM takes over
on a freshly loaded page, and the replacement recipe is learned from that
exploration.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from . import fetcher as fetcher_module
from . import reader as reader_module
from .fetcher import Page
from .models import Source
from .reader import ReadResult
from .recipe import (
    RECIPES_DIR,
    Recipe,
    derive_recipe,
    groups_from_result,
    items_from_groups,
    load_recipe,
    save_recipe,
)

MODE_REPLAY = "replay"
MODE_RESCUE = "rescue"
MODE_EXPLORE = "explore"


class ReplayFailed(RuntimeError):
    """A saved recipe could not be replayed against the page as it is now."""


@dataclass
class StageOutcome:
    """What the scrape stage produced, plus what the runner needs to clean up."""

    result: ReadResult
    page: Page
    mode: str = MODE_EXPLORE
    recipe_written: bool = False


def replay(page: Page, recipe: Recipe, count_cap: int) -> ReadResult:
    """Execute a recipe deterministically. Raises :class:`ReplayFailed`."""
    for index, step in enumerate(recipe.steps):
        op = step.get("op") if isinstance(step, dict) else None
        if op == "scroll":
            if page.scrolls_remaining <= 0:
                raise ReplayFailed(f"step {index}: scroll budget exhausted")
            try:
                message = fetcher_module.scroll_once(page)
            except Exception as exc:
                raise ReplayFailed(
                    f"step {index}: scroll failed: {type(exc).__name__}: {exc}"
                ) from exc
            if not str(message).startswith("scrolled down"):
                raise ReplayFailed(f"step {index}: {message}")
        else:
            raise ReplayFailed(f"step {index}: unsupported step {op!r}")

    try:
        raw = fetcher_module.inspect(recipe.expr)
    except Exception as exc:
        raise ReplayFailed(f"extract: {type(exc).__name__}: {exc}") from exc

    groups = groups_from_result(raw, recipe.path)
    if len(groups) < recipe.min_count:
        raise ReplayFailed(
            f"extract: found {len(groups)} groups, expected at least {recipe.min_count}"
        )
    items, total, with_required = items_from_groups(groups, recipe.field_map)
    if with_required < max(1, math.ceil(total / 2)):
        raise ReplayFailed(
            f"extract: title/url missing on {total - with_required}/{total} groups"
        )
    return ReadResult(items=items[:count_cap], turns=0, llm_calls=0, tokens=0)


def _rescue_hint(exc: ReplayFailed, recipe: Recipe) -> str:
    steps = json.dumps(recipe.steps) if recipe.steps else "[]"
    return (
        "A SAVED RECIPE (a recorded replay of an earlier exploration of this "
        "source) failed, so you are taking over.\n"
        f"FAILURE: {exc}\n"
        f"RECIPE STEPS: {steps}\n"
        f"RECIPE EXTRACT EXPR: {recipe.expr[:600]}\n"
        "The page has been loaded fresh. Re-explore it and call finish with the items."
    )


def read_stage(
    page: Page,
    source: Source,
    sort: str,
    count_cap: int,
    *,
    use_replay: bool = True,
    recipes_dir: str | Path | None = None,
    open_page: Callable[[str], Page] | None = None,
    close_page: Callable[[Page], None] | None = None,
    read_fn: Callable[..., ReadResult] | None = None,
) -> StageOutcome:
    """Replay if we can, rescue with the LLM if we cannot, learn a recipe."""
    directory = Path(recipes_dir) if recipes_dir is not None else RECIPES_DIR
    opener = open_page or fetcher_module.open_page
    closer = close_page or fetcher_module.close_page
    explore = read_fn or reader_module.read

    original_page = page
    recipe = load_recipe(source.id, sort, directory) if use_replay else None
    mode = MODE_EXPLORE

    if recipe is not None:
        try:
            result = replay(page, recipe, count_cap)
            return StageOutcome(result=result, page=page, mode=MODE_REPLAY)
        except ReplayFailed as exc:
            # Replay may have scrolled the page or the site may be serving a
            # different variant; hand the LLM a freshly loaded tab. If the
            # reload itself fails, continue on the page we have.
            try:
                fresh = opener(source.url_for_sort(sort))
            except Exception:
                pass
            else:
                closer(page)
                page = fresh
            hint = _rescue_hint(exc, recipe)
            mode = MODE_RESCUE
            try:
                result = explore(page, source, count_cap, hint=hint)
            except BaseException:
                # The runner only knows about the original page, so a fresh
                # rescue tab must not leak when exploration fails.
                if page is not original_page:
                    closer(page)
                raise
    else:
        result = explore(page, source, count_cap)

    written = False
    learned = derive_recipe(getattr(result, "trace", None), result.items, source.id, sort)
    if learned is not None:
        try:
            save_recipe(learned, directory)
            written = True
        except OSError:
            written = False
    return StageOutcome(result=result, page=page, mode=mode, recipe_written=written)
