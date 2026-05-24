# Annotation UI

A Gradio interface for reviewing `TASK13_AUDIT` factor labels. The UI reads existing audit JSON; it does not generate them.

## Launch

```powershell
python scripts/annotation_app.py `
  --data-root "path/to/extract_root" `
  --annotation-root artifacts/annotations/factors `
  --export-root artifacts/annotations/exports `
  --annotator-id your_name `
  --host 127.0.0.1 `
  --port 7860
```

## Features

- filter by ticker, filing date, factor text, and confidence band
- compare model label vs human label
- save user labels and accepted labels
- export JSONL or CSV for downstream training

## Input contract

The UI reads files at:

`Extract/<TICKER>/<TICKER>_<MM-DD-YYYY>_<10-K|10-Q>_TASK13_AUDIT.json`

## Output files

- per-filing annotations:
  `artifacts/annotations/factors/<TICKER>/<YYYY-MM-DD>_TASK13_ANNOTATIONS.json`
- reviewer exports:
  `artifacts/annotations/exports/<timestamp>_annotations.jsonl` (or `.csv`)

## Export schema

Each row contains:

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

## Downstream

Convert exports into SFT and DPO datasets with:

```powershell
python scripts/build_annotation_training_datasets.py `
  --annotation-export "path/to/annotation_export.jsonl" `
  --build both `
  --sft-output-dir artifacts/datasets/hf_cot_sft_from_annotations `
  --dpo-output-dir artifacts/datasets/hf_cot_dpo_from_annotations
```

See [annotation_training_datasets.md](./annotation_training_datasets.md) for the converter details.
