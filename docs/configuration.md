# Configuration

The repo defaults to a relative project layout, but every major path can be overridden with environment variables.

Use [.env.example](../.env.example) as the template.

`.env.example` is committed in the repo root. Copy it to `.env` only if you want stable local defaults; none of the path variables are mandatory when you pass explicit CLI arguments.

## What is actually required

- training from local artifacts:
  no environment variables are required if you pass `--dataset_path`, `--output_dir`, and related CLI flags
- annotation UI:
  no environment variables are required if you pass `--data-root`, `--annotation-root`, and `--export-root`
- Hugging Face publishing:
  `HF_TOKEN` is required unless you are already logged in through the local `hf` CLI
- original upstream OpenAI extraction pipeline:
  `OPENAI_API_KEY` was required in the source project, but that upstream extraction runner is not mirrored into this public repo yet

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
