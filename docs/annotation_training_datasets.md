# Annotation-Derived Training Datasets

`build_annotation_training_datasets.py` converts annotation export files into training datasets.

## Supported inputs

The script accepts either:

- one export file
- one directory containing export files

Supported formats:

- `*_annotations.jsonl`
- `*_annotations.csv`

These are the same exports produced by `scripts/annotation_app.py`.

## Required input fields

The converter expects these fields in the export:

- `record_id`
- `ticker`
- `filing`
- `filing_date`
- `factor`
- `model_label`
- `model_confidence`
- `accepted_label`

It also uses these fields when present:

- `reasoning_chain`
- `evidence_text`
- `historical_context_text`
- `accepted_source`
- `user_label`
- `user_notes`

## Row filtering

Rows are kept only if all of these are true:

- `filing_date` can be normalized to ISO date form
- `accepted_label` is present and maps to one of the five allowed labels
- the filing year maps into the current fixed split policy

Rows are dropped when:

- `accepted_label` is missing
- `accepted_label` is invalid
- `filing_date` cannot be parsed
- the filing year falls outside the current train / validation / test year buckets

If multiple export files contain the same `record_id`, the converter keeps the last file after sort order on `source_export_file`.

## Split policy

The script reuses the current fixed year-based split:

- train: 2015-2022
- validation: 2023
- test: 2024-2026

Only non-empty splits are saved.

## SFT dataset semantics

The SFT builder produces one supervised row per accepted annotation.

Behavior:

- the prompt is rebuilt from `ticker`, `filing`, `filing_date`, `factor`, `evidence_text`, and optional `historical_context_text`
- the target label is always `accepted_label`
- if `accepted_label == model_label`, the script reuses the exported `reasoning_chain`
- otherwise, the script synthesizes a short accepted-label-aligned reasoning string

This is a human-accepted-label SFT dataset, not a teacher-only dataset.

## DPO dataset semantics

The DPO builder constructs one pair per accepted annotation.

It does not pair multiple reviewers against each other.

Current pairing rule:

- `chosen` is the accepted-label completion
- `rejected` is:
  - the model-label completion, if `model_label != accepted_label`
  - otherwise a synthetic wrong-label completion

So the current DPO meaning is:

- `accepted_over_model`
  when the reviewer overruled the model
- `accepted_over_synthetic_wrong_label`
  when the reviewer accepted the model label and the script needs a negative pair anyway

This is a human-preference DPO dataset, not the same thing as the repo's return-guided DPO builder.

## Output commands

Build both dataset families:

```powershell
python scripts/build_annotation_training_datasets.py `
  --annotation-export "path/to/your_annotation_export.jsonl" `
  --build both `
  --sft-output-dir artifacts/datasets/hf_cot_sft_from_annotations `
  --dpo-output-dir artifacts/datasets/hf_cot_dpo_from_annotations
```

Build only SFT:

```powershell
python scripts/build_annotation_training_datasets.py `
  --annotation-export "path/to/your_annotation_export.jsonl" `
  --build sft
```

Build only DPO:

```powershell
python scripts/build_annotation_training_datasets.py `
  --annotation-export "path/to/your_annotation_export.jsonl" `
  --build dpo
```
