# Training and Inference Workflows

## Before training

This repo does not generate `Extract/` from raw SEC filings by itself. The public training flow starts from:

- an existing `Extract/` tree with `*_TASK13_AUDIT.json`, or
- a saved local HF dataset on disk

If you do not already have `Extract/`, start from:

- [Vandy-NLPasset-26-G1/RAFE_Dataset](https://huggingface.co/datasets/Vandy-NLPasset-26-G1/RAFE_Dataset)

See [pipeline_scope.md](./pipeline_scope.md) for the exact boundary.

## Default-path behavior

All training scripts have repo-local defaults wired through:

- [`.env.example`](../.env.example)
- [`rafe/project_paths.py`](../rafe/project_paths.py)

That means you have two supported styles:

- explicit CLI paths
- repo-default paths under `artifacts/` and `data/`

Use explicit paths in examples and docs. Use repo-default mode only when you intentionally match the local layout.

## 1. Build the auditor SFT dataset

```powershell
python scripts/build_sft_dataset.py `
  --extract-root "path/to/your_extract_root" `
  --output-dir artifacts/datasets/hf_cot_sft
```

If you want the human-reviewed path instead of the raw teacher-audit path:

```powershell
python scripts/build_annotation_training_datasets.py `
  --annotation-export "path/to/your_annotation_export.jsonl" `
  --build sft `
  --sft-output-dir artifacts/datasets/hf_cot_sft_from_annotations
```

Schema details for this builder live in [annotation_training_datasets.md](./annotation_training_datasets.md).

Input:

- `Extract/{TICKER}/*_TASK13_AUDIT.json`

Output:

- saved HF dataset with `train` / `validation` / `test`
- each row contains `messages`, `ticker`, `factor`, `report_date`, and teacher labels

## 2. Train SFT

Explicit-arg form:

```powershell
python scripts/train_sft.py `
  --model_path Qwen/Qwen3-8B `
  --dataset_path artifacts/datasets/hf_cot_sft `
  --output_dir artifacts/adapters/sft
```

Repo-default form:

```powershell
python scripts/train_sft.py
```

Notes:

- this script trains a LoRA adapter on top of a 4-bit loaded base model
- it now accepts CLI args directly; the no-arg form just resolves to repo defaults
- the script can either warm-start from the latest adapter weights or resume from the latest checkpoint

## 3. Build the return-guided DPO dataset

```powershell
python scripts/build_dpo_dataset.py `
  --extract-root "path/to/your_extract_root" `
  --prices-root "path/to/your_prices_root" `
  --output-dir artifacts/datasets/hf_cot_dpo
```

Input:

- `TASK13_AUDIT` rows from `Extract/`
- daily equity price CSVs plus SPY benchmark files

What it does:

- flattens factor-level Task 1.3 rows
- attaches 21-trading-day simple returns and SPY excess returns
- buckets returns into sentiment-style preference labels
- builds `prompt`, `chosen`, and `rejected` pairs

If you want human-preference DPO from accepted annotation exports instead of return-guided DPO:

```powershell
python scripts/build_annotation_training_datasets.py `
  --annotation-export "path/to/your_annotation_export.jsonl" `
  --build dpo `
  --dpo-output-dir artifacts/datasets/hf_cot_dpo_from_annotations
```

That human-preference builder is documented in [annotation_training_datasets.md](./annotation_training_datasets.md).

## 4. Train DPO

```powershell
python scripts/train_dpo.py `
  --model_path Qwen/Qwen3-8B `
  --dataset_path artifacts/datasets/hf_cot_dpo `
  --sft_adapter_path artifacts/adapters/sft `
  --output_dir artifacts/adapters/dpo
```

## 5. Train GRPO

```powershell
python scripts/train_grpo.py `
  --model_path Qwen/Qwen3-8B `
  --dataset_path artifacts/datasets/hf_cot_dpo `
  --dpo_adapter_path artifacts/adapters/dpo `
  --output_dir artifacts/adapters/grpo
```

GRPO here is a training-stage alignment method. It consumes prompt-style data plus reward functions derived from label alignment, confidence behavior, and return alignment.

## 6. Online preference refinement

`train_online_dpo.py` is the current scaffold for iterative DPO rounds using heuristic RM / PRM-style scoring over sampled completions.

```powershell
python scripts/train_online_dpo.py `
  --prompt_dataset_path artifacts/datasets/hf_cot_dpo `
  --sft_adapter_path artifacts/adapters/sft `
  --output_dir artifacts/adapters/online_dpo
```

## 7. Merge an adapter into a deployable model

```powershell
python scripts/merge_adapter.py `
  --base-model Qwen/Qwen3-8B `
  --adapter-path artifacts/adapters/grpo `
  --merged-output artifacts/merged/auditor
```

`merge_adapter.py` needs access to the base model weights, either by downloading from Hugging Face or by resolving a local cached copy.

## 8. Serve the merged model and run it directly

Start `sglang`:

```powershell
python -m sglang.launch_server `
  --model-path artifacts/merged/auditor `
  --port 30000 `
  --dtype bfloat16 `
  --reasoning-parser qwen3
```

Run one prompt:

```powershell
python examples/openai_chat.py --base-url http://127.0.0.1:30000/v1
```

## 9. TTC and batch inference utilities

### `sglang_ttc.py`

This is an inference-time augmentation utility, not a fourth fine-tuning method.

In this repo, TTC means repeated sampling from a served model and then aggregating the candidate outputs by vote and confidence. It is useful when you want:

- test-time compute instead of another training run
- best-of-N style stabilization for label outputs
- a quick comparison between single-pass and repeated-sampling behavior

Example:

```powershell
python scripts/sglang_ttc.py `
  --dataset-path artifacts/datasets/hf_cot_sft `
  --split test `
  --ttc-n 3
```

### `qbatch.py`

Runs a merged model against a saved miner or auditor dataset and writes flattened CSV / JSON outputs.

Use it when you already have:

- a running `sglang` server
- a saved local dataset

Example:

```powershell
python scripts/qbatch.py `
  --mode auditor `
  --auditor-dataset artifacts/datasets/hf_cot_sft `
  --output-json artifacts/eval/signals.json `
  --output-csv artifacts/eval/signals.csv
```

### `batch_inference_sglang.py`

Runs a two-stage miner -> auditor local serving pipeline over raw markdown files.

It expects:

- raw markdown files shaped like `TICKER_FORM_YYYY-MM-DD.md`
- a miner LoRA adapter
- an auditor LoRA adapter

Example:

```powershell
python scripts/batch_inference_sglang.py `
  --raw_root "path/to/your_mda_raw_root" `
  --miner_adapter artifacts/adapters/miner `
  --auditor_adapter artifacts/adapters/auditor `
  --out_root artifacts/pipeline_runs/miner_auditor
```

## 10. Utility modules worth knowing

- `scripts/inspect_extract_snapshot.py`
  quick sanity check for `Extract/` counts, years, labels, and tickers
- `rafe/forward_returns_1m.py`
  attaches 21-trading-day simple returns and SPY excess returns
- `rafe/online_dpo_utils.py`
  parses completions and scores sampled candidates for online preference rounds

## 11. Annotation and training boundary

The public repo now supports both of these paths:

- `Extract/` -> `build_sft_dataset.py`
- `Extract/` + prices -> `build_dpo_dataset.py`
- `annotation export JSONL / CSV` -> `build_annotation_training_datasets.py`

The distinction is:

- `build_dpo_dataset.py`
  return-guided preference construction
- `build_annotation_training_datasets.py`
  human-accepted-label supervision and human-preference DPO construction

## 12. Dependency and hardware notes

What the code actually assumes:

- CUDA GPU training, not CPU-only training
- LoRA / QLoRA style fine-tuning, not full-parameter fine-tuning
- 4-bit base-model loading in the Unsloth-based training stack

The exact memory fit depends on:

- sequence length
- batch size
- gradient accumulation
- whether you change the base model size

If you hit OOM first, reduce:

- `--per_device_train_batch_size`
- `--per_device_eval_batch_size`
- `--gradient_accumulation_steps`
- `--max_seq_len`

Package split:

- `requirements.txt`
  common runtime, Gradio, datasets, HF Hub, OpenAI client, and general utilities
- `requirements-train.txt`
  training-specific stack layered on top of `requirements.txt`, including `torch`, `trl`, `peft`, `safetensors`, and `unsloth`

## 13. Publish data or models to Hugging Face

See [hf_publish.md](./hf_publish.md) for the upload helpers included in this repo.
