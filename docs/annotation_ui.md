# Annotation UI

The repository includes a Gradio annotation interface for `TASK13_AUDIT` files.

This UI starts from existing Task 1.3 audit JSONs. It does not create `TASK13_AUDIT` from raw filings by itself.

## Launch

```powershell
python scripts/annotation_app.py `
  --data-root "path/to/your_extract_root" `
  --annotation-root artifacts/annotations/factors `
  --export-root artifacts/annotations/exports `
  --annotator-id your_name `
  --host 127.0.0.1 `
  --port 7860
```

## What the UI supports

- filter by ticker, filing date, factor text, and confidence band
- compare model label vs human label
- save user labels and accepted labels
- export JSONL or CSV for downstream RL / preference workflows

## Files written by the UI

- per-filing annotation docs:
  `artifacts/annotations/factors/<TICKER>/<YYYY-MM-DD>_TASK13_ANNOTATIONS.json`
- reviewer exports:
  `artifacts/annotations/exports/<timestamp>_annotations.jsonl`
  or
  `artifacts/annotations/exports/<timestamp>_annotations.csv`

## Export schema

The JSONL / CSV exports contain reviewer-friendly flattened rows such as:

- `record_id`
- `ticker`
- `filing`
- `filing_date`
- `factor`
- `evidence_text`
- `historical_context_text`
- `reasoning_chain`
- `model_label`
- `model_confidence`
- `user_label`
- `accepted_label`
- `accepted_source`
- `user_notes`

## Current downstream boundary

Today, `build_dpo_dataset.py` reads `TASK13_AUDIT` plus price data and constructs preference pairs automatically. It does not directly ingest the annotation export files yet.

So the current situation is:

- annotation exports are a human-review artifact
- accepted labels can be used to derive new supervision or preference data
- a dedicated `annotation export -> training dataset` converter is not included in this public repo yet

## Input contract

The UI expects files shaped like:

`Extract/<TICKER>/<TICKER>_<MM-DD-YYYY>_<10-K|10-Q>_TASK13_AUDIT.json`

That matches the current `My data/Extract` snapshot.
