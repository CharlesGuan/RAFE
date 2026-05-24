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

The repo now includes a direct converter for annotation exports:

```powershell
python scripts/build_annotation_training_datasets.py `
  --annotation-export "path/to/your_annotation_export.jsonl" `
  --build both `
  --sft-output-dir artifacts/datasets/hf_cot_sft_from_annotations `
  --dpo-output-dir artifacts/datasets/hf_cot_dpo_from_annotations
```

Current situation:

- `build_annotation_training_datasets.py`
  converts accepted annotation exports into SFT and human-preference DPO datasets
- `build_dpo_dataset.py`
  remains the return-guided builder that starts from `TASK13_AUDIT` plus price data

For the exact schema assumptions and chosen / rejected construction rules, see [annotation_training_datasets.md](./annotation_training_datasets.md).

## Input contract

The UI expects files shaped like:

`Extract/<TICKER>/<TICKER>_<MM-DD-YYYY>_<10-K|10-Q>_TASK13_AUDIT.json`

That matches the current `My data/Extract` snapshot.
