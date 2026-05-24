# Pipeline Scope

This repo covers the public command line, training, inference, and annotation stages of RAFE. The flows can start from one of:

- raw SEC filings downloaded through the public CLI in this repo
- `MDA_Raw/{TICKER}/{TICKER}_{FORM}_{YYYY-MM-DD}.md`
- `Extract/{TICKER}/*_TASK13_AUDIT.json`
- a saved local HF dataset (e.g. `hf_cot_sft`, `hf_cot_dpo`)
- a merged model or adapter from Hugging Face

The published starting point for external users is [Vandy-NLPasset-26-G1/RAFE_Dataset](https://huggingface.co/datasets/Vandy-NLPasset-26-G1/RAFE_Dataset).

## Public raw-filing path in this repo

The public raw-filing path in this repo has four stages:

1. download SEC filings
2. write section text under `MDA_Raw/`
3. Task 1.2 evidence extraction
4. Task 1.3 factor audit

The public commands are:

- `rafe download-filings`
- `rafe extract-subfactors`
- `rafe predict-sentiment`

This path uses the released miner and auditor models.

## Original source pipeline

The original source project still contains the earlier research pipeline that turns raw SEC filings into `Extract/` with OpenAI-based extraction and audit stages. In that source project these stages are implemented in:

- `rafe.extract_mda`
- `rafe.extract_factors`
- `rafe.score_factors`
- `scripts/run_task12_task13_api.py`
- `scripts/run_task13_batch_retry.py`

Use that source codebase if you need the original research path or the earlier batch-oriented OpenAI workflow.

## What this repo covers

- SEC filing download into local raw HTML and section text
- miner inference from `MDA_Raw/` to `TASK12_EXTRACTIONS`
- auditor inference from `TASK12_EXTRACTIONS` to `TASK13_AUDIT`
- dataset builders read `Extract/`
- the annotation UI reads `TASK13_AUDIT` JSON
- SFT, DPO, GRPO, and online DPO train on datasets built from `Extract/` or from annotation exports
- inference runs against saved datasets or local markdown / Task12 JSON shaped for the miner / auditor runners
