# Data and Models

## Local source directories

Paths used as the source of truth while building the public snapshots:

- Raw MD&A: `E:\nlpas\paper verification\Paper Verify code data\My data\MDA_Raw`
- Extract / audit JSONs: `E:\nlpas\paper verification\Paper Verify code data\My data\Extract`
- Training code: `E:\nlpas\RAFE_NLP_assest_management-main (1)\RAFE_NLP_assest_management-main`
- Auxiliary scripts: `E:\nlpas\stock`
- Annotation UI source: `E:\nlpas\rafe`

## Hugging Face datasets

Org: [Vandy-NLPasset-26-G1 datasets](https://huggingface.co/datasets/Vandy-NLPasset-26-G1)

Raw and extract umbrella repo:

- [RAFE_Dataset](https://huggingface.co/datasets/Vandy-NLPasset-26-G1/RAFE_Dataset)

Training-ready datasets:

- [hf_cot_sft](https://huggingface.co/datasets/Vandy-NLPasset-26-G1/hf_cot_sft)
- [hf_cot_dpo_v2](https://huggingface.co/datasets/Vandy-NLPasset-26-G1/hf_cot_dpo_v2)
- [hf_cot_dpo_v3](https://huggingface.co/datasets/Vandy-NLPasset-26-G1/hf_cot_dpo_v3)
- [hf_extract_sft_v5](https://huggingface.co/datasets/Vandy-NLPasset-26-G1/hf_extract_sft_v5)
- [hf_auditor_v2](https://huggingface.co/datasets/Vandy-NLPasset-26-G1/hf_auditor_v2)
- [hf_miner_v2](https://huggingface.co/datasets/Vandy-NLPasset-26-G1/hf_miner_v2)
- [NLP_dataasset](https://huggingface.co/datasets/Vandy-NLPasset-26-G1/NLP_dataasset)

`RAFE_Dataset` contents:

- `MDA_Raw/` — raw MD&A snapshots
- `Extract/` — `*_TASK12_EXTRACTIONS.json`, `*_TASK13_AUDIT.json`, `*_FACTORS_DETAILED.json`
- dataset card

## Hugging Face models

Org: [Vandy-NLPasset-26-G1](https://huggingface.co/Vandy-NLPasset-26-G1)

- [NLP_32B](https://huggingface.co/Vandy-NLPasset-26-G1/NLP_32B)
- [NLP_7B](https://huggingface.co/Vandy-NLPasset-26-G1/NLP_7B)
- [qwen3_8b_thinking_sft_out](https://huggingface.co/Vandy-NLPasset-26-G1/qwen3_8b_thinking_sft_out)
- [qwen3_8b_thinking_sft_merged_v2](https://huggingface.co/Vandy-NLPasset-26-G1/qwen3_8b_thinking_sft_merged_v2)
- [qwen3_8b_thinking_dpo_merged_v1](https://huggingface.co/Vandy-NLPasset-26-G1/qwen3_8b_thinking_dpo_merged_v1)
- [qwen3_8b_thinking_grpo_merged_v1](https://huggingface.co/Vandy-NLPasset-26-G1/qwen3_8b_thinking_grpo_merged_v1)
- [skywork_reward_v2_qwen3_4b](https://huggingface.co/Vandy-NLPasset-26-G1/skywork_reward_v2_qwen3_4b)
- [cot_dpo_adapter](https://huggingface.co/Vandy-NLPasset-26-G1/cot_dpo_adapter)
- [cot_grpo_adapter_v2_ckpt400](https://huggingface.co/Vandy-NLPasset-26-G1/cot_grpo_adapter_v2_ckpt400)
- [cot_grpo_adapter_v2](https://huggingface.co/Vandy-NLPasset-26-G1/cot_grpo_adapter_v2)
- [qwen3_8b_miner](https://huggingface.co/Vandy-NLPasset-26-G1/qwen3_8b_miner)
- [qwen3_8b_miner_adapter](https://huggingface.co/Vandy-NLPasset-26-G1/qwen3_8b_miner_adapter)

## Layout

- `RAFE_Dataset` holds raw `MDA_Raw` and `Extract` snapshots
- task-specific `hf_*` repos hold training-ready datasets
- the model org holds adapters and merged checkpoints
