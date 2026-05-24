# Training and Inference

The training flow starts from an `Extract/` tree with `*_TASK13_AUDIT.json`, or from a saved local HF dataset. To download a ready-made `Extract/`, use [Vandy-NLPasset-26-G1/RAFE_Dataset](https://huggingface.co/datasets/Vandy-NLPasset-26-G1/RAFE_Dataset).

All training scripts accept explicit CLI paths or fall back to defaults from [`.env.example`](../.env.example) and [`rafe/project_paths.py`](../rafe/project_paths.py).

## 0. Public command line

The repo exposes a public command line after installation:

```powershell
rafe --help
```

For the raw-filing path:

```powershell
rafe download-filings --tickers AAPL,MSFT --forms 10-K --start-date 2023-01-01 --end-date 2024-12-31
rafe extract-subfactors --raw-root "path/to/your_mda_raw_root" --model qwen3-8b-miner
rafe predict-sentiment --task12-root artifacts/pipeline_runs/stage1_task12 --model qwen3-8b-grpo
```

## 1. Build the auditor SFT dataset

```powershell
python scripts/build_sft_dataset.py `
  --extract-root "path/to/extract_root" `
  --output-dir artifacts/datasets/hf_cot_sft
```

For the human-reviewed version:

```powershell
python scripts/build_annotation_training_datasets.py `
  --annotation-export "path/to/annotation_export.jsonl" `
  --build sft `
  --sft-output-dir artifacts/datasets/hf_cot_sft_from_annotations
```

Input: `Extract/{TICKER}/*_TASK13_AUDIT.json`
Output: a saved HF dataset with `train` / `validation` / `test` splits. Each row contains `messages`, `ticker`, `factor`, `report_date`, and teacher labels.

## 2. Train SFT

```powershell
rafe train --stage sft `
  --model_path Qwen/Qwen3-8B `
  --dataset_path artifacts/datasets/hf_cot_sft `
  --output_dir artifacts/adapters/sft
```

Or with repo defaults:

```powershell
rafe train --stage sft
```

The script trains a LoRA adapter on top of a 4-bit base model. It can warm-start from the latest adapter weights or resume from the latest checkpoint.

## 3. Build the return-guided DPO dataset

```powershell
python scripts/build_dpo_dataset.py `
  --extract-root "path/to/extract_root" `
  --prices-root "path/to/prices_root" `
  --output-dir artifacts/datasets/hf_cot_dpo
```

Input: `TASK13_AUDIT` rows plus daily equity price CSVs and SPY benchmark files.

The builder flattens factor-level Task 1.3 rows, attaches 21-trading-day simple returns and SPY excess returns, buckets returns into sentiment-style labels, and emits `prompt` / `chosen` / `rejected` triples.

For a human-preference DPO dataset from annotation exports:

```powershell
python scripts/build_annotation_training_datasets.py `
  --annotation-export "path/to/annotation_export.jsonl" `
  --build dpo `
  --dpo-output-dir artifacts/datasets/hf_cot_dpo_from_annotations
```

## 4. Train DPO

```powershell
rafe train --stage dpo `
  --model_path Qwen/Qwen3-8B `
  --dataset_path artifacts/datasets/hf_cot_dpo `
  --sft_adapter_path artifacts/adapters/sft `
  --output_dir artifacts/adapters/dpo
```

## 5. Train GRPO

```powershell
rafe train --stage grpo `
  --model_path Qwen/Qwen3-8B `
  --dataset_path artifacts/datasets/hf_cot_dpo `
  --dpo_adapter_path artifacts/adapters/dpo `
  --output_dir artifacts/adapters/grpo
```

GRPO consumes prompt-style data with reward functions over label alignment, confidence behavior, and return alignment.

## 6. Online DPO

```powershell
rafe train --stage online-dpo `
  --prompt_dataset_path artifacts/datasets/hf_cot_dpo `
  --sft_adapter_path artifacts/adapters/sft `
  --output_dir artifacts/adapters/online_dpo
```

The stage-specific aliases remain available:

- `rafe train-sft`
- `rafe train-dpo`
- `rafe train-grpo`
- `rafe train-online-dpo`

Iterative DPO rounds using heuristic RM / PRM-style scoring over sampled completions.

## 7. Merge an adapter

```powershell
python scripts/merge_adapter.py `
  --base-model Qwen/Qwen3-8B `
  --adapter-path artifacts/adapters/grpo `
  --merged-output artifacts/merged/auditor
```

`merge_adapter.py` needs the base model — either downloaded from Hugging Face or available in a local cache.

## 8. Serve and call the merged model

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

## 9. Inference-time utilities

### `sglang_ttc.py`

Test-time compute over a served model: repeatedly samples and aggregates the candidates by vote and confidence. Useful for best-of-N stabilization or for comparing single-pass against repeated-sampling behavior.

```powershell
python scripts/sglang_ttc.py `
  --dataset-path artifacts/datasets/hf_cot_sft `
  --split test `
  --ttc-n 3
```

### `qbatch.py`

Runs a served model against a saved miner or auditor dataset and writes flattened CSV / JSON.

```powershell
python scripts/qbatch.py `
  --mode auditor `
  --auditor-dataset artifacts/datasets/hf_cot_sft `
  --output-json artifacts/eval/signals.json `
  --output-csv artifacts/eval/signals.csv
```

### `batch_inference_sglang.py`

Two-stage miner → auditor pipeline over raw markdown files. Expects `TICKER_FORM_YYYY-MM-DD.md` files plus a miner adapter and an auditor adapter.

```powershell
python scripts/batch_inference_sglang.py `
  --raw_root "path/to/mda_raw_root" `
  --miner_adapter artifacts/adapters/miner `
  --auditor_adapter artifacts/adapters/auditor `
  --out_root artifacts/pipeline_runs/miner_auditor
```

For the same stages as separate public commands:

- `rafe extract-subfactors` writes `TASK12_EXTRACTIONS`
- `rafe predict-sentiment` writes `TASK13_AUDIT`

Open-source presets download local checkpoints when needed. Closed-source presets require an API key.

## 10. Performance metrics

See [performance_metrics.md](./performance_metrics.md).

## 11. Utility modules

- `scripts/inspect_extract_snapshot.py` — sanity check for `Extract/` counts, years, labels, tickers
- `rafe/forward_returns_1m.py` — attaches 21-trading-day simple returns and SPY excess returns
- `rafe/online_dpo_utils.py` — parses completions and scores sampled candidates for online preference rounds

## 12. Dataset paths summary

- `Extract/` → `build_sft_dataset.py` (teacher-labeled SFT)
- `Extract/` + prices → `build_dpo_dataset.py` (return-guided DPO)
- annotation export → `build_annotation_training_datasets.py` (human-accepted SFT and human-preference DPO)

## 13. Hardware

- CUDA GPU (no CPU-only training)
- LoRA / QLoRA fine-tuning
- 4-bit base loading via Unsloth

Memory depends on sequence length, batch size, gradient accumulation, and base model size. On OOM, reduce:

- `--per_device_train_batch_size`
- `--per_device_eval_batch_size`
- `--gradient_accumulation_steps`
- `--max_seq_len`

Package split:

- `requirements.txt` — runtime, Gradio, datasets, HF Hub, OpenAI client, utilities
- `requirements-train.txt` — adds `torch`, `trl`, `peft`, `safetensors`, `unsloth`

## 14. Publishing

See [hf_publish.md](./hf_publish.md).
