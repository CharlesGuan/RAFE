# Training and Inference Workflows

## 1. Build the Auditor SFT dataset

```powershell
python scripts/build_sft_dataset.py `
  --extract-root "path/to/your_extract_root" `
  --output-dir artifacts/datasets/hf_cot_sft
```

## 2. Train SFT

```powershell
python scripts/train_sft.py `
  --model_path Qwen/Qwen3-8B `
  --dataset_path artifacts/datasets/hf_cot_sft `
  --output_dir artifacts/adapters/sft
```

## 3. Build the return-guided DPO dataset

```powershell
python scripts/build_dpo_dataset.py `
  --extract-root "path/to/your_extract_root" `
  --prices-root "path/to/your_prices_root" `
  --output-dir artifacts/datasets/hf_cot_dpo
```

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

## 6. Online preference refinement

`train_online_dpo.py` is the current scaffold for online DPO rounds using RM and optional PRM scoring.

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

Run batched auditor inference:

```powershell
python scripts/qbatch.py `
  --mode auditor `
  --auditor-dataset artifacts/datasets/hf_cot_sft `
  --output-json artifacts/eval/signals.json `
  --output-csv artifacts/eval/signals.csv
```

Run TTC over the served model:

```powershell
python scripts/sglang_ttc.py `
  --dataset-path artifacts/datasets/hf_cot_sft `
  --split test `
  --ttc-n 3
```

## 9. Full miner -> auditor pipeline

```powershell
python scripts/batch_inference_sglang.py `
  --raw_root "path/to/your_mda_raw_root" `
  --miner_adapter artifacts/adapters/miner `
  --auditor_adapter artifacts/adapters/auditor `
  --out_root artifacts/pipeline_runs/miner_auditor
```

## 10. Publish data or models to Hugging Face

See [hf_publish.md](./hf_publish.md) for the upload helpers included in this repo.
