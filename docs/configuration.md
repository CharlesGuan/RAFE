# Configuration

The repo defaults to a relative project layout, but every major path can be overridden with environment variables.

Use [.env.example](../.env.example) as the template.

## Core data roots

- `RAFE_DATA_DIR`
- `RAFE_MDA_ROOT`
- `RAFE_EXTRACT_ROOT`
- `RAFE_PRICES_ROOT`

## Artifact roots

- `RAFE_ARTIFACTS_DIR`
- `RAFE_DATASET_DIR`
- `RAFE_SFT_DATASET_DIR`
- `RAFE_DPO_DATASET_DIR`
- `RAFE_ADAPTER_DIR`
- `RAFE_SFT_ADAPTER_DIR`
- `RAFE_DPO_ADAPTER_DIR`
- `RAFE_GRPO_ADAPTER_DIR`
- `RAFE_MERGED_MODEL_DIR`
- `RAFE_ANNOTATION_DIR`
- `RAFE_ANNOTATION_EXPORT_DIR`

## Hugging Face publishing

- `HF_TOKEN`
- `RAFE_HF_DATASET_REPO_ID`
- `RAFE_HF_MODEL_REPO_ID`
- `RAFE_HF_PRIVATE`

The shared defaults live in [rafe/project_paths.py](../rafe/project_paths.py).

