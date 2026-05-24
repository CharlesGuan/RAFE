# Pipeline Scope

This public repo is intentionally centered on the reusable training, inference, and annotation layers.

## Supported entry points

You can use this repo directly when you already have one of the following:

- `Extract/{TICKER}/*_TASK13_AUDIT.json`
- a saved local HF dataset such as `hf_cot_sft` or `hf_cot_dpo`
- merged models or adapters published on Hugging Face

For most external users, the practical starting point is:

- [Vandy-NLPasset-26-G1/RAFE_Dataset](https://huggingface.co/datasets/Vandy-NLPasset-26-G1/RAFE_Dataset)

## What is not mirrored here yet

The original source project contains the upstream extraction pipeline that turns raw SEC filings into `Extract/` artifacts:

1. raw SEC HTML or markdown
2. MD&A extraction
3. Task 1.2 evidence extraction
4. Task 1.3 factor audit

In the source project, those stages lived in components such as:

- `rafe.extract_mda`
- `rafe.extract_factors`
- `rafe.score_factors`
- `scripts/run_task12_task13_api.py`
- `scripts/run_task13_batch_retry.py`

Those runners are not yet included in this public repo. So the public repo is not currently a full fresh-clone, end-to-end SEC ingestion system.

If you need to run the upstream raw-filing pipeline yourself today, the practical recommendation is to use the original internal/source worktree as the reference implementation. Do not assume this public repo alone is sufficient for that stage yet.

## Practical implication

If you are an external reader, assume:

- dataset builders in this repo begin from `Extract/`
- annotation begins from `TASK13_AUDIT`
- SFT / DPO / GRPO begin from training datasets built from `Extract/`
- direct model inference begins from saved datasets or raw markdown already shaped for the miner / auditor runners

If you need a reproducible public quick start today, use the published dataset and model repos first, then use this GitHub repo as the orchestration and documentation layer.
