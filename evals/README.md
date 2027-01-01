# Evals

The static suite (`uv run pytest`) covers deterministic behaviour. The evals
cover the LLM-driven extraction step, which cannot be asserted statically
because its output is model-dependent.

The harness answers three questions for one extraction model:

1. **Correct?** field accuracy, whole-case pass rate, required-field pass rate,
   hallucination rate.
2. **Fast?** mean / p50 / p95 wall latency per item.
3. **Cheap?** prompt, completion, and total tokens; optional USD cost when
   per-1M-token prices are supplied.

## Layout

```
evals/
  extraction.py              # CLI + harness
  scoring.py                 # pure scoring/metrics functions
  dataset.py                 # JSONL loader
  data/extraction.jsonl      # labelled golden cases
  fixtures/extraction_responses.json
  baselines/extraction.json  # checked-in baseline to compare against
  results/                   # transient runs (gitignored)
```

## Commands

```bash
# Offline, deterministic: replay recorded responses, no network or API key.
uv run python -m evals.extraction --mode replay

# Live: call the configured LLM_EXTRACT_* model over the dataset.
uv run python -m evals.extraction --mode live

# Live + overwrite fixtures for later replay; also refresh the baseline.
uv run python -m evals.extraction --mode record --write-baseline

# Include cost (USD per 1M tokens).
uv run python -m evals.extraction --mode live \
  --price-in 0.15 --price-out 0.60
```

Useful flags: `--dataset`, `--data-model`, `--fixtures`, `--baseline`,
`--results-dir`, `--no-compare`, `--fail-on-regression`.

Each run writes the full per-case report to `evals/results/<timestamp>.json`
and prints a summary plus a delta table against the baseline. With
`--fail-on-regression` it exits non-zero when correctness drops or tokens/cost
rise.

## Dataset format

One JSON object per line:

```json
{"id": "missing-optionals", "item": {"title": "T", "url": "https://…", "body": "Question: …"}, "expected": {"question": "…", "company": null}}
```

- `expected` is a partial field map. Fields not mentioned are ignored.
- An expected value of `null` means “must stay absent”; filling it counts as a
  hallucination.
- `expect_no_row: true` means the extractor should emit no row at all (e.g. an
  empty body or a post that contains no question).

## Scoring

- Strings: NFKC-normalised, whitespace-collapsed, casefolded, trailing `.` and
  surrounding quotes stripped, then exact matched.
- Lists: order-insensitive set match after the same string normalisation.
- Enums/numbers/bools: exact; bools are not treated as numbers.
- `case_pass_rate`: a case passes when exactly one row is emitted (or zero for
  `expect_no_row`), every expected field matches, every required model field is
  present, and there is no API/parse error.
- `hallucination_rate`: filled `null`-expected fields / total `null`-expected
  fields.

## Current baseline

Recorded with `openai/gpt-4o-mini` (via OpenRouter) against the repo's
`data_model.yaml` and the 12-case dataset, priced at $0.15/$0.60 per 1M tokens:

- 9/12 cases pass (0.75), field accuracy 0.974, hallucination rate 0.0
- mean latency ~1.66 s, total 4,788 tokens, estimated cost ~$0.0010

The three failing cases are intentional signals, not harness noise:
`empty-body` and `no-question-rant` extract the data-model description as a
`question`, and `level-not-stated` extracts a whole sentence instead of the
question. They are the first candidates for prompt/extraction improvements.
