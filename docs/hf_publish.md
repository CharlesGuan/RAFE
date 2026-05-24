# Hugging Face Publishing

Helpers for uploading datasets and models to the Hugging Face Hub.

## Layout

- [Vandy-NLPasset-26-G1/RAFE_Dataset](https://huggingface.co/datasets/Vandy-NLPasset-26-G1/RAFE_Dataset) — raw `MDA_Raw/` and `Extract/` snapshots plus the dataset card
- task-specific dataset repos: `hf_cot_sft`, `hf_cot_dpo_v3`, `hf_extract_sft_v5`, `hf_auditor_v2`, `hf_miner_v2`, etc.
- model repos: adapters and merged checkpoints for SFT, DPO, GRPO, and other variants

## Update `MDA_Raw` and `Extract`

```powershell
$env:HF_TOKEN="your_hf_token"
python scripts/upload_dataset_snapshot_to_hf.py `
  --repo-id "Vandy-NLPasset-26-G1/RAFE_Dataset" `
  --mda-root "path/to/mda_raw_root" `
  --extract-root "path/to/extract_root"
```

Re-run when the raw or extracted data changes.

## Publish a model or adapter

```powershell
$env:HF_TOKEN="your_hf_token"
python scripts/upload_path_to_hf.py `
  --repo-id "Vandy-NLPasset-26-G1/your-model-repo" `
  --repo-type model `
  --local-path "path/to/local_model_or_adapter_dir"
```
