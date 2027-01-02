# AGENTS.md — working on scrapeit

If you are an AI agent asked to use, extend, or debug this repo, read this first.
It tells you the three places configuration lives, the pipeline, and the rules
that must not be broken.

## The three customization surfaces

Everything a user changes lives in exactly three files. Do not add a fourth
without a very good reason.

| file | what it controls | format |
|---|---|---|
| `.env` | LLM #1 (scrape), LLM #2 (extract), exit endpoint + auth | dotenv, see `.env.example` |
| `sources.yaml` | where to mine | list of `{id, url, sort_urls?}` |
| `data_model.yaml` | the fields the extractor fills | `{name, description, fields[]}` |

If a task is "make it scrape X" — that is `sources.yaml`.
If a task is "change what comes out" — that is `data_model.yaml`.
If a task is "use a different model / POST somewhere else" — that is `.env`.
Only touch `scrapeit/*.py` when the user wants a new *behaviour*, not new config.

`recipes/` is generated state learned from run traces (like `_staging/`), not a
configuration surface. Do not ask users to hand-write it.

## Pipeline

```
runner.run_all
  └─ per source (sequential, failure-isolated)
       fetcher.open_page(url)            # CDP into the user's logged-in Chrome
       replay.read_stage(...)            # recipe hit  -> deterministic replay, 0 LLM
         │                                 no recipe   -> reader.read(...) + learn
         │                                 replay fails -> reload, LLM rescue + relearn
         ├─ recipe.replay(...)           # scrolls + one inspect expression
         └─ reader.read(...)             # LLM #1: explore, record trace, return items
       sink.write_staging(...)           # raw items  -> _staging/
       extract.extract(items, model)     # LLM #2: fill data_model.yaml
       sink.write_extracted(...)         # rows       -> _staging/
       sink.post(...)                    # rows       -> SINK_ENDPOINT_URL
       sink.write_run_record(...)        # metrics    -> runs/
```

Module responsibilities:

| module | owns | must never |
|---|---|---|
| `config.py` | reading `.env` | do I/O beyond the environment |
| `models.py` | `Item`, `Source`, `RunRecord` | know about HTTP or LLMs |
| `sources.py` | loading/validating `sources.yaml` | fetch anything |
| `datamodel.py` | loading `data_model.yaml`, building the extraction prompt, validating rows | call an LLM |
| `fetcher.py` | CDP + scrolling | contain any LLM call |
| `reader.py` | LLM #1 exploration, recording the trace | touch Chrome except through `fetcher` |
| `trace.py` | `Step`/`Trace` of browse operations | inspect the browser or call an LLM |
| `recipe.py` | deriving/storing recipes from traces | call an LLM or invent selectors |
| `replay.py` | deterministic replay, validation, LLM rescue, learning | hide a replay failure |
| `extract.py` | LLM #2 field filling | fetch or scrape |
| `sink.py` | staging files, run records, the POST | parse HTML |
| `runner.py` | orchestration + per-source error isolation | contain prompt text |

## Hard rules

1. **No LLM in `fetcher.py`.** It is deterministic by design.
2. **Missing beats guessed.** Nullable fields stay null; the extractor is told to
   omit rather than invent. Do not add "fallback" values.
3. **Failure is per-source.** A crash in one source must be recorded in its
   `RunRecord` and must not stop the run. `run_source` never raises.
4. **`count` is a cap, not a quota.** Never paginate to fill a number.
5. **Never retry a 4xx** other than 429 — the payload is wrong, not the network.
   `sink.PermanentPostError` exists for exactly this; do not swallow it.
6. **Never commit `.env`.** It is gitignored; keep it that way.
7. **Recipes are learned from traces, never invented.** A recipe is only saved
   when the recorded inspect output actually reproduced the finished items. On
   replay, structure validation (>= `min_count` groups, required fields on a
   majority) decides; never gate on item counts, which change daily. A replay
   failure is never silent: it falls back to the LLM and is visible in the run
   record's `mode` (`replay` / `rescue` / `explore`).

## Common tasks

**Add a source.** Append to `sources.yaml`:
```yaml
- id: some:site
  url: https://some.site/page
```
Then `uv run python -m scrapeit --sources sources.yaml`. No code changes.

**Change the output fields.** Edit `data_model.yaml`. The extraction prompt is
generated from it by `datamodel.DataModel.prompt_block()`; validation comes from
`datamodel.validate()`. Keep types loose — this is a prompt, not a schema.

**Point it at a different API.** Set `SINK_ENDPOINT_URL` +
`SINK_AUTH_HEADER`/`SINK_AUTH_SCHEME`/`SINK_AUTH_TOKEN` in `.env`. `SINK_MODE=batch`
sends one request per source; `SINK_MODE=item` sends one per row.

**Debug a failing source.** Read `runs/<slug>__<timestamp>.json` — it has the
error, mode (`replay`/`rescue`/`explore`), turn count, token count, and wall
time. Raw payloads live in `_staging/`; learned recipes live in `recipes/`.
To force exploration and refresh a recipe, run with `--no-replay`.

**Run tests.** `uv run pytest` — static, no network/Chrome/LLM.

**Run an eval.** `uv run python -m evals.extraction --mode replay` (offline) or
`--mode live` (configured `LLM_EXTRACT_*` model). See `evals/README.md`.
Never make the static test suite depend on a live LLM or browser.

## Future work

`todo.md` holds the design notes for everything not built. It is **gitignored** —
local only, and deliberately not linked from `README.md`.

Replay is built: a successful exploration is mined for a recipe (the scrolls and
inspect expression that returned the items), saved in `recipes/`, and replayed
without an LLM next time. If a replay fails, the LLM rescues that run and the
recipe is re-learned.
