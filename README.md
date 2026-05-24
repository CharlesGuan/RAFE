# RAFE

RAFE is a cleaned public codebase for Reasoning-Augmented Factor Extraction from SEC filings. This repo pulls together the usable parts of the current local project stack:

- factor extraction and auditor dataset builders
- SFT, DPO, GRPO, and online DPO training entry points
- adapter merge and `sglang` inference utilities
- a Gradio UI for human annotation of `TASK13_AUDIT` data

The goal is to give one GitHub repository that explains:

1. where the data lives
2. where the trained models live
3. how to build training datasets
4. how to fine-tune and merge models
5. how to run the fine-tuned model directly
6. how to annotate data through a UI

## Repository layout

- [scripts](./scripts)
  CLI entry points for dataset build, training, merge, inference, TTC, and annotation.
- [rafe](./rafe)
  Shared dataset, path, training, and annotation utilities.
- [examples](./examples)
  Minimal examples for calling a served fine-tuned model directly.
- [docs](./docs)
  Data/model registry, training flows, and annotation UI notes.

Important supporting docs:

- [Configuration](./docs/configuration.md)
- [Pipeline Scope](./docs/pipeline_scope.md)
- [Training and Inference](./docs/training_and_inference.md)
- [Annotation UI](./docs/annotation_ui.md)
- [Data and Models](./docs/data_and_models.md)
- [HF Publishing](./docs/hf_publish.md)
- [Repo Checks](./docs/repo_checks.md)

## Quick start

Install the common dependencies:

```powershell
python -m pip install -r requirements.txt
```

Install the training stack when you need SFT / DPO / GRPO:

```powershell
python -m pip install -r requirements-train.txt
```

Optional environment setup:

```powershell
Copy-Item .env.example .env
```

## Scope before you run anything

This public repo starts from one of these entry points:

- an existing `Extract/` tree containing `*_TASK13_AUDIT.json`
- a local Hugging Face dataset saved to disk
- published datasets and models under the RAFE Hugging Face organization

It does not yet vendor the original raw SEC -> MD&A -> Task 1.2 -> Task 1.3 extraction runners. In practice that means a fresh external user normally needs to:

1. download [RAFE_Dataset](https://huggingface.co/datasets/Vandy-NLPasset-26-G1/RAFE_Dataset), or
2. point `--extract-root` at their own compatible `Extract/` snapshot.

See [docs/pipeline_scope.md](./docs/pipeline_scope.md) for the exact boundary.

## Main workflows

### Build training datasets

```powershell
python scripts/build_sft_dataset.py --extract-root "path/to/your_extract_root"
python scripts/build_dpo_dataset.py --extract-root "path/to/your_extract_root" --prices-root "path/to/your_prices_root"
python scripts/build_annotation_training_datasets.py --annotation-export "path/to/your_annotation_export.jsonl" --build both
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
python scripts/annotation_app.py --data-root "path/to/your_extract_root" --port 7860
```

### Inspect an Extract snapshot

```powershell
python scripts/inspect_extract_snapshot.py --extract-root "path/to/your_extract_root"
```

## Data and models

Public asset registry:

- dataset org: [Vandy-NLPasset-26-G1 datasets](https://huggingface.co/datasets/Vandy-NLPasset-26-G1)
- published raw snapshot repo: [RAFE_Dataset](https://huggingface.co/datasets/Vandy-NLPasset-26-G1/RAFE_Dataset)
- model org: [Vandy-NLPasset-26-G1](https://huggingface.co/Vandy-NLPasset-26-G1)

See [docs/data_and_models.md](./docs/data_and_models.md) for the current local source paths and the published Hugging Face assets.

## Notes on scope

This repo is intentionally a curated extraction from several internal RAFE worktrees. The public version keeps the pipeline surface that is useful to a new user and drops the surrounding scratchpad clutter.
