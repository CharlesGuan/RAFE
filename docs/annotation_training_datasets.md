# Annotation-Derived Training Datasets

`build_annotation_training_datasets.py` converts annotation exports into SFT and DPO datasets.

## Inputs

A single file or a directory of files, in either format:

- `*_annotations.jsonl`
- `*_annotations.csv`

These are the exports produced by `scripts/annotation_app.py`.

## Required fields

- `record_id`
- `ticker`
- `filing`
- `filing_date`
- `factor`
- `model_label`
- `model_confidence`
- `accepted_label`

Used when present:

- `reasoning_chain`
- `evidence_text`
- `historical_context_text`
- `accepted_source`
- `user_label`
- `user_notes`

## Row filtering

A row is kept when:

- `filing_date` parses to ISO date form
- `accepted_label` is present and is one of the five allowed labels
- the filing year falls in the train / validation / test buckets

Otherwise the row is dropped.

When the same `record_id` appears in multiple export files, the converter keeps the one from the last file in sort order of `source_export_file`.

## Split policy

Year-based, hard-coded:

- train: 2015–2022
- validation: 2023
- test: 2024–2026

Only non-empty splits are saved.

## SFT semantics

One supervised row per accepted annotation.

- the prompt is rebuilt from `ticker`, `filing`, `filing_date`, `factor`, `evidence_text`, and `historical_context_text`
- the target label is `accepted_label`
- if `accepted_label == model_label`, the row reuses the exported `reasoning_chain`
- otherwise the script synthesizes a short reasoning string aligned to `accepted_label`

## DPO semantics

One pair per accepted annotation. Pairing is within a single row, not across reviewers.

- `chosen` is the `accepted_label` completion
- `rejected` is the `model_label` completion when `model_label != accepted_label`, otherwise a synthetic wrong-label completion

So pairs fall into two kinds:

- `accepted_over_model` — reviewer overruled the model
- `accepted_over_synthetic_wrong_label` — reviewer accepted the model label; the negative is synthesized

This is human-preference DPO, distinct from the return-guided DPO in `build_dpo_dataset.py`.

## Commands

Build both:

```powershell
python scripts/build_annotation_training_datasets.py `
  --annotation-export "path/to/annotation_export.jsonl" `
  --build both `
  --sft-output-dir artifacts/datasets/hf_cot_sft_from_annotations `
  --dpo-output-dir artifacts/datasets/hf_cot_dpo_from_annotations
```

SFT only:

```powershell
python scripts/build_annotation_training_datasets.py `
  --annotation-export "path/to/annotation_export.jsonl" `
  --build sft
```

DPO only:

```powershell
python scripts/build_annotation_training_datasets.py `
  --annotation-export "path/to/annotation_export.jsonl" `
  --build dpo
```
