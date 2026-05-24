from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from huggingface_hub import snapshot_download
from openai import OpenAI

from rafe.project_paths import ARTIFACTS_DIR


MODEL_DOWNLOAD_DIR = ARTIFACTS_DIR / "models"


@dataclass(frozen=True)
class ModelPreset:
    task: str
    name: str
    provider: str
    model_id: str
    repo_id: str | None = None
    description: str = ""


MODEL_PRESETS: list[ModelPreset] = [
    ModelPreset(
        task="miner",
        name="qwen3-8b-miner",
        provider="open-source",
        model_id="Vandy-NLPasset-26-G1/qwen3_8b_miner",
        repo_id="Vandy-NLPasset-26-G1/qwen3_8b_miner",
        description="Open-source miner checkpoint from the public Hugging Face org.",
    ),
    ModelPreset(
        task="miner",
        name="gpt-5-mini",
        provider="closed-source",
        model_id="gpt-5-mini",
        description="Closed-source API model for extraction.",
    ),
    ModelPreset(
        task="miner",
        name="gpt-5-nano",
        provider="closed-source",
        model_id="gpt-5-nano",
        description="Closed-source API model for extraction.",
    ),
    ModelPreset(
        task="auditor",
        name="qwen3-8b-sft",
        provider="open-source",
        model_id="Vandy-NLPasset-26-G1/qwen3_8b_thinking_sft_merged_v2",
        repo_id="Vandy-NLPasset-26-G1/qwen3_8b_thinking_sft_merged_v2",
        description="Open-source SFT auditor checkpoint.",
    ),
    ModelPreset(
        task="auditor",
        name="qwen3-8b-dpo",
        provider="open-source",
        model_id="Vandy-NLPasset-26-G1/qwen3_8b_thinking_dpo_merged_v1",
        repo_id="Vandy-NLPasset-26-G1/qwen3_8b_thinking_dpo_merged_v1",
        description="Open-source DPO auditor checkpoint.",
    ),
    ModelPreset(
        task="auditor",
        name="qwen3-8b-grpo",
        provider="open-source",
        model_id="Vandy-NLPasset-26-G1/qwen3_8b_thinking_grpo_merged_v1",
        repo_id="Vandy-NLPasset-26-G1/qwen3_8b_thinking_grpo_merged_v1",
        description="Open-source GRPO auditor checkpoint.",
    ),
    ModelPreset(
        task="auditor",
        name="gpt-5-mini",
        provider="closed-source",
        model_id="gpt-5-mini",
        description="Closed-source API model for factor audit.",
    ),
    ModelPreset(
        task="auditor",
        name="gpt-5-nano",
        provider="closed-source",
        model_id="gpt-5-nano",
        description="Closed-source API model for factor audit.",
    ),
]


def list_model_presets(task: str) -> list[ModelPreset]:
    return [preset for preset in MODEL_PRESETS if preset.task == task]


def get_model_preset(task: str, name: str) -> ModelPreset:
    normalized = name.strip().lower()
    for preset in MODEL_PRESETS:
        if preset.task == task and preset.name.lower() == normalized:
            return preset
    choices = ", ".join(preset.name for preset in list_model_presets(task))
    raise ValueError(f"Unknown {task} model preset: {name}. Available presets: {choices}")


def format_model_presets(task: str) -> str:
    lines = []
    for preset in list_model_presets(task):
        lines.append(f"{preset.name} [{preset.provider}] - {preset.description}")
    return "\n".join(lines)


def ensure_open_model_downloaded(
    preset: ModelPreset,
    download_root: Path | None = None,
    assume_yes: bool = False,
) -> Path:
    target_root = Path(download_root or MODEL_DOWNLOAD_DIR)
    target_dir = target_root / preset.name
    if target_dir.exists():
        return target_dir

    if not assume_yes:
        answer = input(
            f"Open-source model `{preset.repo_id}` is not downloaded. Download to `{target_dir}` now? [y/N]: "
        ).strip().lower()
        if answer not in {"y", "yes"}:
            raise RuntimeError("Model download declined.")

    target_dir.parent.mkdir(parents=True, exist_ok=True)
    snapshot_download(repo_id=str(preset.repo_id), local_dir=str(target_dir), local_dir_use_symlinks=False)
    return target_dir


def build_closed_model_client(api_key: str, base_url: str | None = None) -> OpenAI:
    kwargs = {"api_key": api_key}
    if base_url:
        kwargs["base_url"] = base_url
    return OpenAI(**kwargs)
