# Pipeline Scope

This repo covers the training, inference, and annotation stages of RAFE. The flows start from one of:

- `Extract/{TICKER}/*_TASK13_AUDIT.json`
- a saved local HF dataset (e.g. `hf_cot_sft`, `hf_cot_dpo`)
- a merged model or adapter from Hugging Face

The published starting point for external users is [Vandy-NLPasset-26-G1/RAFE_Dataset](https://huggingface.co/datasets/Vandy-NLPasset-26-G1/RAFE_Dataset).

## Upstream stage (not in this repo)

The pipeline that turns raw SEC filings into `Extract/` lives in a separate codebase and has four stages:

1. raw SEC HTML or markdown
2. MD&A extraction
3. Task 1.2 evidence extraction
4. Task 1.3 factor audit

In the source project these stages are implemented in:

- `rafe.extract_mda`
- `rafe.extract_factors`
- `rafe.score_factors`
- `scripts/run_task12_task13_api.py`
- `scripts/run_task13_batch_retry.py`

To run the upstream stage, use that source codebase. This repo expects `Extract/` as input.

## What this repo covers

- dataset builders read `Extract/`
- the annotation UI reads `TASK13_AUDIT` JSON
- SFT, DPO, GRPO, and online DPO train on datasets built from `Extract/` or from annotation exports
- inference runs against saved datasets or raw markdown shaped for the miner / auditor runners
