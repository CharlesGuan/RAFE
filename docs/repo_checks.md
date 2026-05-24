# Repo Checks

Useful lightweight checks before publishing or handing off the repo:

## Inspect an Extract snapshot

```powershell
python scripts/inspect_extract_snapshot.py --extract-root "path/to/your_extract_root"
```

## Rebuild the SFT dataset smoke output

```powershell
python scripts/build_sft_dataset.py `
  --extract-root "path/to/your_extract_root" `
  --output-dir artifacts/datasets/hf_cot_sft_smoke
```

## Validate script entry points

```powershell
python scripts/build_sft_dataset.py --help
python scripts/build_dpo_dataset.py --help
python scripts/annotation_app.py --help
python scripts/build_annotation_training_datasets.py --help
```
