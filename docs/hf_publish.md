# Hugging Face Publishing

This repo is the orchestration layer. Raw snapshots, training datasets, adapters, and merged models should live on the Hugging Face Hub.

## Publish `MDA_Raw` and `Extract` to the dataset repo

```powershell
$env:HF_TOKEN="your_hf_token"
python scripts/upload_dataset_snapshot_to_hf.py `
  --repo-id "Vandy-NLPasset-26-G1/RAFE_Dataset" `
  --mda-root "path/to/your_mda_raw_root" `
  --extract-root "path/to/your_extract_root"
```

## Publish a merged model or adapter to a model repo

```powershell
$env:HF_TOKEN="your_hf_token"
python scripts/upload_path_to_hf.py `
  --repo-id "Vandy-NLPasset-26-G1/your-model-repo" `
  --repo-type model `
  --local-path "path/to/your_local_model_or_adapter_dir"
```

## Recommended split

- `Vandy-NLPasset-26-G1/RAFE_Dataset`
  Raw `MDA_Raw` and `Extract` snapshots
- task-specific dataset repos
  `hf_cot_sft`, `hf_cot_dpo_v3`, `hf_extract_sft_v5`, and similar training-ready outputs
- model repos
  adapters and merged models such as SFT, DPO, and GRPO variants

