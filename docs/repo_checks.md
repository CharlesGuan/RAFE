# Repo Checks

Quick checks before publishing or handing off the repo.

## Inspect an Extract snapshot

```powershell
python scripts/inspect_extract_snapshot.py --extract-root "path/to/extract_root"
```

## Rebuild an SFT smoke dataset

```powershell
python scripts/build_sft_dataset.py `
  --extract-root "path/to/extract_root" `
  --output-dir artifacts/datasets/hf_cot_sft_smoke
```

## Validate script entry points

```powershell
python scripts/build_sft_dataset.py --help
python scripts/build_dpo_dataset.py --help
python scripts/download_sec_filings.py --help
python scripts/extract_subfactors.py --help
python scripts/predict_sentiment.py --help
python scripts/performance_metrics.py --help
python scripts/annotation_app.py --help
python scripts/build_annotation_training_datasets.py --help
```
