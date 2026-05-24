# Configuration

Most paths can be passed as CLI arguments. Environment variables are an alternative for stable local defaults.

[.env.example](../.env.example) is the template. Copy it to `.env` if you want defaults; it is not required when you pass explicit CLI flags.

## Requirements

- training from local artifacts: no env vars needed if you pass `--dataset_path`, `--output_dir`, etc.
- annotation UI: no env vars needed if you pass `--data-root`, `--annotation-root`, `--export-root`.
- Hugging Face publishing: `HF_TOKEN` is required, unless you are already logged in via the `hf` CLI.
- SEC filing download: `SEC_USER_AGENT` is required unless you pass `--user-agent` to `download-filings`.
- `OPENAI_API_KEY` is used when you choose a closed-source extraction or audit model from the public CLI.
- `OPENAI_API_KEY` is also used by the original upstream extraction pipeline in the separate source codebase.

## Data roots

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

## Hugging Face

- `HF_TOKEN`
- `RAFE_HF_DATASET_REPO_ID`
- `RAFE_HF_MODEL_REPO_ID`
- `RAFE_HF_PRIVATE`

## SEC download

- `SEC_USER_AGENT`

## Closed-source model access

- `OPENAI_API_KEY`

Defaults are defined in [rafe/project_paths.py](../rafe/project_paths.py).
