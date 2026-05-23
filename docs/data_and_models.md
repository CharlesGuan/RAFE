# Data and Model Registry

## Current local source directories

These are the local source-of-truth paths used while extracting this public repo:

- Raw MD&A:
  `E:\nlpas\paper verification\Paper Verify code data\My data\MDA_Raw`
- Extract / audit JSONs:
  `E:\nlpas\paper verification\Paper Verify code data\My data\Extract`
- Training code base:
  `E:\nlpas\RAFE_NLP_assest_management-main (1)\RAFE_NLP_assest_management-main`
- Auxiliary scripts:
  `E:\nlpas\stock`
- Annotation UI source:
  `E:\nlpas\rafe`

## Hugging Face destinations

Dataset org and repositories:

- Main dataset org page:
  [Vandy-NLPasset-26-G1 datasets](https://huggingface.co/datasets/Vandy-NLPasset-26-G1)
- Planned umbrella dataset repo for raw MD&A and Extract snapshots:
  [Vandy-NLPasset-26-G1/RAFE_Dataset](https://huggingface.co/datasets/Vandy-NLPasset-26-G1/RAFE_Dataset)
- Existing published datasets under the org include:
  - [hf_cot_sft](https://huggingface.co/datasets/Vandy-NLPasset-26-G1/hf_cot_sft)
  - [hf_cot_dpo_v3](https://huggingface.co/datasets/Vandy-NLPasset-26-G1/hf_cot_dpo_v3)
  - [hf_extract_sft_v5](https://huggingface.co/datasets/Vandy-NLPasset-26-G1/hf_extract_sft_v5)
  - [hf_auditor_v2](https://huggingface.co/datasets/Vandy-NLPasset-26-G1/hf_auditor_v2)
  - [hf_miner_v2](https://huggingface.co/datasets/Vandy-NLPasset-26-G1/hf_miner_v2)

Model org and repositories:

- Main model org page:
  [Vandy-NLPasset-26-G1](https://huggingface.co/Vandy-NLPasset-26-G1)
- Existing published models under the org include:
  - [qwen3_8b_thinking_sft_merged_v2](https://huggingface.co/Vandy-NLPasset-26-G1/qwen3_8b_thinking_sft_merged_v2)
  - [qwen3_8b_thinking_dpo_merged_v1](https://huggingface.co/Vandy-NLPasset-26-G1/qwen3_8b_thinking_dpo_merged_v1)
  - [qwen3_8b_thinking_grpo_merged_v1](https://huggingface.co/Vandy-NLPasset-26-G1/qwen3_8b_thinking_grpo_merged_v1)
  - [cot_dpo_adapter](https://huggingface.co/Vandy-NLPasset-26-G1/cot_dpo_adapter)
  - [cot_grpo_adapter_v2](https://huggingface.co/Vandy-NLPasset-26-G1/cot_grpo_adapter_v2)
  - [qwen3_8b_miner](https://huggingface.co/Vandy-NLPasset-26-G1/qwen3_8b_miner)
  - [qwen3_8b_miner_adapter](https://huggingface.co/Vandy-NLPasset-26-G1/qwen3_8b_miner_adapter)

## Recommended public mapping

- Put raw `MDA_Raw` and `Extract` snapshots in `RAFE_Dataset`.
- Keep training-ready `hf_*` datasets in their current task-specific Hugging Face dataset repos.
- Keep merged models and adapters under the model org.
- Use this GitHub repo as the orchestration and documentation layer that links those assets together.

