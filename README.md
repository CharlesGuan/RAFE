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

- [Configuration](./docs/configuration.md)
- [Pipeline Scope](./docs/pipeline_scope.md)
- [Training and Inference](./docs/training_and_inference.md)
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

The training, inference, and annotation flows start from an `Extract/` tree of `*_TASK13_AUDIT.json` files. You can:

- download [Vandy-NLPasset-26-G1/RAFE_Dataset](https://huggingface.co/datasets/Vandy-NLPasset-26-G1/RAFE_Dataset), or
- point `--extract-root` at your own `Extract/` snapshot.

The upstream stage that turns raw SEC filings into `Extract/` lives in a separate codebase; see [docs/pipeline_scope.md](./docs/pipeline_scope.md).

## Main workflows

### Build training datasets

```powershell
python scripts/build_sft_dataset.py --extract-root "path/to/extract_root"
python scripts/build_dpo_dataset.py --extract-root "path/to/extract_root" --prices-root "path/to/prices_root"
python scripts/build_annotation_training_datasets.py --annotation-export "path/to/annotation_export.jsonl" --build both
```

### Fine-tune

```powershell
python scripts/train_sft.py --model_path Qwen/Qwen3-8B --dataset_path artifacts/datasets/hf_cot_sft --output_dir artifacts/adapters/sft
python scripts/train_dpo.py --model_path Qwen/Qwen3-8B --dataset_path artifacts/datasets/hf_cot_dpo --sft_adapter_path artifacts/adapters/sft --output_dir artifacts/adapters/dpo
python scripts/train_grpo.py --model_path Qwen/Qwen3-8B --dataset_path artifacts/datasets/hf_cot_dpo --dpo_adapter_path artifacts/adapters/dpo --output_dir artifacts/adapters/grpo
python scripts/train_online_dpo.py --prompt_dataset_path artifacts/datasets/hf_cot_dpo --sft_adapter_path artifacts/adapters/sft --output_dir artifacts/adapters/online_dpo
```

### Merge and serve

```powershell
python scripts/merge_adapter.py --adapter-path artifacts/adapters/grpo --merged-output artifacts/merged/auditor
python -m sglang.launch_server --model-path artifacts/merged/auditor --port 30000 --dtype bfloat16 --reasoning-parser qwen3
python examples/openai_chat.py --base-url http://127.0.0.1:30000/v1
```

### Annotate `TASK13_AUDIT`

```powershell
python scripts/annotation_app.py --data-root "path/to/extract_root" --port 7860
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
