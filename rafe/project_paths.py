from __future__ import annotations

import os
from pathlib import Path


PROJ_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = Path(os.getenv("RAFE_DATA_DIR", PROJ_ROOT / "data"))
ARTIFACTS_DIR = Path(os.getenv("RAFE_ARTIFACTS_DIR", PROJ_ROOT / "artifacts"))

MDA_RAW_DIR = Path(os.getenv("RAFE_MDA_ROOT", DATA_DIR / "MDA_Raw"))
EXTRACT_DIR = Path(os.getenv("RAFE_EXTRACT_ROOT", DATA_DIR / "Extract"))
PRICES_DIR = Path(os.getenv("RAFE_PRICES_ROOT", DATA_DIR / "prices"))

DATASET_DIR = Path(os.getenv("RAFE_DATASET_DIR", ARTIFACTS_DIR / "datasets"))
SFT_DATASET_DIR = Path(os.getenv("RAFE_SFT_DATASET_DIR", DATASET_DIR / "hf_cot_sft"))
DPO_DATASET_DIR = Path(os.getenv("RAFE_DPO_DATASET_DIR", DATASET_DIR / "hf_cot_dpo"))

ADAPTER_DIR = Path(os.getenv("RAFE_ADAPTER_DIR", ARTIFACTS_DIR / "adapters"))
SFT_ADAPTER_DIR = Path(os.getenv("RAFE_SFT_ADAPTER_DIR", ADAPTER_DIR / "sft"))
DPO_ADAPTER_DIR = Path(os.getenv("RAFE_DPO_ADAPTER_DIR", ADAPTER_DIR / "dpo"))
GRPO_ADAPTER_DIR = Path(os.getenv("RAFE_GRPO_ADAPTER_DIR", ADAPTER_DIR / "grpo"))
ONLINE_DPO_ADAPTER_DIR = Path(os.getenv("RAFE_ONLINE_DPO_ADAPTER_DIR", ADAPTER_DIR / "online_dpo"))
MINER_ADAPTER_DIR = Path(os.getenv("RAFE_MINER_ADAPTER_DIR", ADAPTER_DIR / "miner"))
AUDITOR_ADAPTER_DIR = Path(os.getenv("RAFE_AUDITOR_ADAPTER_DIR", ADAPTER_DIR / "auditor"))

MERGED_DIR = Path(os.getenv("RAFE_MERGED_DIR", ARTIFACTS_DIR / "merged"))
DEFAULT_MERGED_MODEL_DIR = Path(os.getenv("RAFE_MERGED_MODEL_DIR", MERGED_DIR / "auditor"))

ANNOTATION_DIR = Path(os.getenv("RAFE_ANNOTATION_DIR", ARTIFACTS_DIR / "annotations" / "factors"))
ANNOTATION_EXPORT_DIR = Path(
    os.getenv("RAFE_ANNOTATION_EXPORT_DIR", ARTIFACTS_DIR / "annotations" / "exports")
)

EVAL_DIR = Path(os.getenv("RAFE_EVAL_DIR", ARTIFACTS_DIR / "eval"))
TTC_OUTPUT_JSON = Path(os.getenv("RAFE_TTC_OUTPUT_JSON", EVAL_DIR / "sglang_ttc_test.json"))
QBATCH_OUTPUT_CSV = Path(os.getenv("RAFE_QBATCH_OUTPUT_CSV", EVAL_DIR / "signals.csv"))
QBATCH_OUTPUT_JSON = Path(os.getenv("RAFE_QBATCH_OUTPUT_JSON", EVAL_DIR / "signals.json"))
PIPELINE_OUTPUT_DIR = Path(
    os.getenv("RAFE_PIPELINE_OUTPUT_DIR", ARTIFACTS_DIR / "pipeline_runs" / "miner_auditor")
)

