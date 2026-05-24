# RAFE: Reasoning-Augmented Factor Extraction from SEC Filings and Horizon-Targeted Sentiment Alignment via Reinforcement Learning

RAFE (Reasoning-Augmented Factor Extraction) is a pipeline for extracting and auditing investment factors from SEC filings. This repo provides:

- dataset builders for factor extraction and auditor training
- training entry points for SFT, DPO, GRPO, and online DPO
- adapter merging and `sglang` inference utilities
- a Gradio UI for annotating `TASK13_AUDIT` data
- helpers for publishing datasets and models to Hugging Face

## Repository layout

- [scripts](./scripts) — CLI entry points for dataset build, training, merge, inference, TTC, and annotation
- [rafe](./rafe) — shared dataset, path, training, and annotation utilities
- [examples](./examples) — minimal examples for calling a served model
- [docs](./docs) — workflow and reference docs

Docs:

- [Command Line](./docs/command_line.md)
- [End-to-End Example](./docs/end_to_end_example.md)
- [Configuration](./docs/configuration.md)
- [Pipeline Scope](./docs/pipeline_scope.md)
- [Training and Inference](./docs/training_and_inference.md)
- [Performance Metrics](./docs/performance_metrics.md)
- [Annotation UI](./docs/annotation_ui.md)
- [Annotation Training Datasets](./docs/annotation_training_datasets.md)
- [Data and Models](./docs/data_and_models.md)
- [HF Publishing](./docs/hf_publish.md)
- [Repo Checks](./docs/repo_checks.md)

## Install

Common dependencies:

```powershell
python -m pip install -r requirements.txt
```

Training stack (SFT / DPO / GRPO):

```powershell
python -m pip install -r requirements-train.txt
```

Optional `.env`:

```powershell
Copy-Item .env.example .env
```

## Where to start

There are two public entry points:

1. Start from raw SEC filings and run the public command line in this repo.
2. Start from an existing `Extract/` tree of `*_TASK13_AUDIT.json` files.

If you already have `Extract/`, you can:

- download [Vandy-NLPasset-26-G1/RAFE_Dataset](https://huggingface.co/datasets/Vandy-NLPasset-26-G1/RAFE_Dataset), or
- point `--extract-root` at your own snapshot.

The original source project still contains the earlier OpenAI-based upstream pipeline. This repo also exposes a public raw-filing path based on the released miner and auditor models; see [docs/pipeline_scope.md](./docs/pipeline_scope.md).

## Main workflows

### Raw filings to sentiment

```powershell
rafe download-filings --tickers AAPL,MSFT,NVDA --forms 10-K --start-date 2023-01-01 --end-date 2024-12-31
rafe extract-subfactors --raw-root "path/to/your_mda_raw_root" --out-root artifacts/pipeline_runs/stage1_task12
rafe predict-sentiment --task12-root artifacts/pipeline_runs/stage1_task12 --out-root artifacts/pipeline_runs/stage2_task13
```

Full walkthrough: [docs/end_to_end_example.md](./docs/end_to_end_example.md)

### Build training datasets

```powershell
rafe build-sft-dataset --extract-root "path/to/extract_root"
rafe build-dpo-dataset --extract-root "path/to/extract_root" --prices-root "path/to/prices_root"
python scripts/build_annotation_training_datasets.py --annotation-export "path/to/annotation_export.jsonl" --build both
```

### Fine-tune

```powershell
rafe train --stage sft --model_path Qwen/Qwen3-8B --dataset_path artifacts/datasets/hf_cot_sft --output_dir artifacts/adapters/sft
rafe train --stage dpo --model_path Qwen/Qwen3-8B --dataset_path artifacts/datasets/hf_cot_dpo --sft_adapter_path artifacts/adapters/sft --output_dir artifacts/adapters/dpo
rafe train --stage grpo --model_path Qwen/Qwen3-8B --dataset_path artifacts/datasets/hf_cot_dpo --dpo_adapter_path artifacts/adapters/dpo --output_dir artifacts/adapters/grpo
rafe train --stage online-dpo --prompt_dataset_path artifacts/datasets/hf_cot_dpo --sft_adapter_path artifacts/adapters/sft --output_dir artifacts/adapters/online_dpo
```

### Merge and serve

```powershell
python scripts/merge_adapter.py --adapter-path artifacts/adapters/grpo --merged-output artifacts/merged/auditor
python -m sglang.launch_server --model-path artifacts/merged/auditor --port 30000 --dtype bfloat16 --reasoning-parser qwen3
python examples/openai_chat.py --base-url http://127.0.0.1:30000/v1
```

### Performance metrics

```powershell
rafe performance factor --models all --factors all --frequency daily --metrics-root "path/to/your_metrics_root" --extract-root "path/to/your_extract_root" --prices-path "path/to/your_daily_prices.csv"
rafe performance filing --models all --aggregation two-step --frequency monthly --metrics-root "path/to/your_metrics_root" --extract-root "path/to/your_extract_root" --prices-path "path/to/your_daily_prices.csv"
```

### Annotate `TASK13_AUDIT`

```powershell
rafe annotate --data-root "path/to/extract_root" --port 7860
```

### Inspect an Extract snapshot

```powershell
python scripts/inspect_extract_snapshot.py --extract-root "path/to/extract_root"
```

## Data and models

- dataset org: [Vandy-NLPasset-26-G1 datasets](https://huggingface.co/datasets/Vandy-NLPasset-26-G1)
- raw snapshot repo: [RAFE_Dataset](https://huggingface.co/datasets/Vandy-NLPasset-26-G1/RAFE_Dataset)
- model org: [Vandy-NLPasset-26-G1](https://huggingface.co/Vandy-NLPasset-26-G1)

Full registry in [docs/data_and_models.md](./docs/data_and_models.md).
