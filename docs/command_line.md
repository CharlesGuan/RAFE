# Command Line

This repo exposes a public command line under `rafe ...` after installation. The same entry points remain available under `python scripts/...`.

For a single walkthrough from SEC filings to `TASK13_AUDIT`, see [end_to_end_example.md](./end_to_end_example.md).

## Download filings

Download SEC filings for a ticker list and write:

- raw HTML under `data/sec_filings_html/`
- section text under `data/MDA_Raw/`
- a manifest CSV and JSONL

```powershell
rafe download-filings `
  --tickers AAPL,MSFT,NVDA `
  --forms 10-K `
  --start-date 2023-01-01 `
  --end-date 2024-12-31
```

Requirements:

- `SEC_USER_AGENT` must be set, or pass `--user-agent`
- the default text output is MD&A-style section text

## Extract subfactors

Run the miner over markdown filing text and write `*_TASK12_EXTRACTIONS.json`.

```powershell
rafe extract-subfactors `
  --raw-root "path/to/your_mda_raw_root" `
  --out-root artifacts/pipeline_runs/stage1_task12 `
  --miner-adapter artifacts/adapters/miner
```

`extract-subfactors` can connect to an existing OpenAI-compatible server with `--base-url`, or launch a local `sglang` / `vllm` server from a base model plus LoRA adapter.

Model selection:

- `--model qwen3-8b-miner` downloads or reuses an open-source checkpoint
- `--model gpt-5-mini` uses a closed-source API model and requires `--api-key` or `OPENAI_API_KEY`
- `--list-models` prints the available presets

## Predict sentiment

Run the auditor over `TASK12` outputs and write `*_TASK13_AUDIT.json`.

```powershell
rafe predict-sentiment `
  --task12-root artifacts/pipeline_runs/stage1_task12 `
  --out-root artifacts/pipeline_runs/stage2_task13 `
  --auditor-adapter artifacts/adapters/auditor
```

Model selection:

- `--model qwen3-8b-sft`
- `--model qwen3-8b-dpo`
- `--model qwen3-8b-grpo`
- `--model gpt-5-mini`
- `--list-models`

## Fine-tune

```powershell
rafe train --stage sft --model_path Qwen/Qwen3-8B --dataset_path artifacts/datasets/hf_cot_sft --output_dir artifacts/adapters/sft
rafe train --stage dpo --model_path Qwen/Qwen3-8B --dataset_path artifacts/datasets/hf_cot_dpo --sft_adapter_path artifacts/adapters/sft --output_dir artifacts/adapters/dpo
rafe train --stage grpo --model_path Qwen/Qwen3-8B --dataset_path artifacts/datasets/hf_cot_dpo --dpo_adapter_path artifacts/adapters/dpo --output_dir artifacts/adapters/grpo
```

Stage-specific aliases remain available:

- `rafe train-sft`
- `rafe train-dpo`
- `rafe train-grpo`
- `rafe train-online-dpo`

## Open the annotation UI

```powershell
rafe annotate --data-root "path/to/extract_root" --port 7860
```

## Performance metrics

```powershell
rafe performance factor --models all --factors all --frequency daily --metrics-root "path/to/your_metrics_root" --extract-root "path/to/your_extract_root" --prices-path "path/to/your_daily_prices.csv"
rafe performance filing --models all --aggregation two-step --frequency monthly --metrics-root "path/to/your_metrics_root" --extract-root "path/to/your_extract_root" --prices-path "path/to/your_daily_prices.csv"
```
