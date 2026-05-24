from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import datasets
import torch
from trl import SFTConfig, SFTTrainer
from transformers import EarlyStoppingCallback
from unsloth import FastLanguageModel

PROJ_ROOT = Path(__file__).resolve().parents[1]
if str(PROJ_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJ_ROOT))

from rafe.project_paths import SFT_ADAPTER_DIR, SFT_DATASET_DIR
from rafe.train_common import (
    configure_runtime,
    ensure_dir,
    find_latest_checkpoint,
    load_local_hf_dataset,
    load_lora_adapter_weights,
    load_unsloth_model,
    pick_train_eval_splits,
    trainer_init_kwargs,
)


DEFAULT_MODEL_PATH = "Qwen/Qwen3-8B"
DEFAULT_DATASET_PATH = str(SFT_DATASET_DIR)
DEFAULT_OUTPUT_DIR = str(SFT_ADAPTER_DIR)
DEFAULT_MAX_SEQ_LEN = 4096
DEFAULT_NUM_EPOCHS = 3.0
DEFAULT_LEARNING_RATE = 2e-4
DEFAULT_SAVE_STEPS = 50
DEFAULT_PER_DEVICE_TRAIN_BATCH_SIZE = 12
DEFAULT_PER_DEVICE_EVAL_BATCH_SIZE = 12
DEFAULT_GRADIENT_ACCUMULATION_STEPS = 6
DEFAULT_EVAL_RATIO = 0.02
DEFAULT_NUM_PROC = 4
DEFAULT_AUTO_CONTINUE_MODE = "warm_start_latest"

THINK_START = "<think>\n"
THINK_END = "\n</think>\n"
TARGET_MODULES = [
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
]


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train the Task13 auditor SFT adapter.")
    parser.add_argument("--model_path", default=DEFAULT_MODEL_PATH)
    parser.add_argument("--dataset_path", default=DEFAULT_DATASET_PATH)
    parser.add_argument("--output_dir", default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--max_seq_len", type=int, default=DEFAULT_MAX_SEQ_LEN)
    parser.add_argument("--num_epochs", type=float, default=DEFAULT_NUM_EPOCHS)
    parser.add_argument("--learning_rate", type=float, default=DEFAULT_LEARNING_RATE)
    parser.add_argument("--save_steps", type=int, default=DEFAULT_SAVE_STEPS)
    parser.add_argument("--per_device_train_batch_size", type=int, default=DEFAULT_PER_DEVICE_TRAIN_BATCH_SIZE)
    parser.add_argument("--per_device_eval_batch_size", type=int, default=DEFAULT_PER_DEVICE_EVAL_BATCH_SIZE)
    parser.add_argument("--gradient_accumulation_steps", type=int, default=DEFAULT_GRADIENT_ACCUMULATION_STEPS)
    parser.add_argument("--eval_ratio", type=float, default=DEFAULT_EVAL_RATIO)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num_proc", type=int, default=DEFAULT_NUM_PROC)
    parser.add_argument(
        "--auto_continue_mode",
        choices=["warm_start_latest", "resume_checkpoint"],
        default=DEFAULT_AUTO_CONTINUE_MODE,
        help="warm_start_latest loads the latest adapter weights into a fresh trainer; "
        "resume_checkpoint passes the latest checkpoint to trainer.train(...).",
    )
    return parser


def safe_json_load(text: str):
    try:
        return json.loads(text)
    except Exception:
        return None


def build_assistant_target(example: dict) -> str:
    messages = example["messages"]
    assistant_raw = messages[-1]["content"]
    obj = safe_json_load(assistant_raw)

    if obj is None:
        reasoning_chain = str(assistant_raw).strip()
        sentiment_label = "neutral"
        confidence_score = 0.5
    else:
        reasoning_chain = str(obj.get("reasoning_chain", "")).strip()
        sentiment_label = str(obj.get("sentiment_label", "neutral"))
        confidence_score = obj.get("confidence_score", 0.5)
        try:
            confidence_score = float(confidence_score)
        except Exception:
            confidence_score = 0.5

    final_json = {
        "sentiment_label": sentiment_label,
        "confidence_score": confidence_score,
    }
    return THINK_START + reasoning_chain + THINK_END + json.dumps(final_json, ensure_ascii=False)


def build_text(example: dict, tokenizer) -> dict:
    messages = list(example["messages"])
    prompt_messages = []
    for message in messages[:-1]:
        prompt_messages.append(
            {
                "role": message["role"],
                "content": message["content"],
            }
        )
    prompt_messages.append(
        {
            "role": "assistant",
            "content": build_assistant_target(example),
        }
    )
    text = tokenizer.apply_chat_template(
        prompt_messages,
        tokenize=False,
        add_generation_prompt=False,
        enable_thinking=True,
    )
    return {"text": text}


def has_messages(example: dict) -> bool:
    return "messages" in example and isinstance(example["messages"], list) and len(example["messages"]) >= 2


def add_length(example: dict, tokenizer) -> dict:
    ids = tokenizer.encode(example["text"], add_special_tokens=False)
    return {"length": len(ids)}


def main() -> None:
    args = build_arg_parser().parse_args()
    configure_runtime()
    datasets.disable_caching()

    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    print(f"[GPU] {gpu_name}", flush=True)
    ensure_dir(args.output_dir)

    print("[1/5] Loading model...", flush=True)
    model, tokenizer = load_unsloth_model(
        model_name=args.model_path,
        max_seq_length=args.max_seq_len,
        lora_r=16,
        lora_alpha=32,
        target_modules=TARGET_MODULES,
    )
    model.print_trainable_parameters()

    latest_checkpoint = find_latest_checkpoint(args.output_dir)
    if args.auto_continue_mode == "warm_start_latest":
        if latest_checkpoint and load_lora_adapter_weights(model, latest_checkpoint):
            print(f"[warm_start] loaded latest adapter weights from {latest_checkpoint}", flush=True)
        else:
            print("[warm_start] no prior checkpoint found; starting fresh", flush=True)
    else:
        if latest_checkpoint:
            print(f"[resume] will resume trainer state from {latest_checkpoint}", flush=True)
        else:
            print("[resume] no checkpoint found; starting fresh", flush=True)

    print("[2/5] Loading dataset...", flush=True)
    dataset_obj = load_local_hf_dataset(args.dataset_path)
    train_ds, eval_ds = pick_train_eval_splits(
        dataset_obj,
        eval_ratio=args.eval_ratio,
        seed=args.seed,
    )
    if eval_ds is None:
        raise ValueError("SFT training needs a validation split or eval_ratio > 0 to create one.")
    print(f"raw train={len(train_ds)} eval={len(eval_ds)}", flush=True)

    train_ds = train_ds.filter(has_messages)
    eval_ds = eval_ds.filter(has_messages)
    print(f"after has_messages train={len(train_ds)} eval={len(eval_ds)}", flush=True)
    if len(train_ds) == 0:
        raise ValueError("The SFT dataset contains no usable rows with a messages field.")

    print("[3/5] Formatting dataset...", flush=True)
    train_ds = train_ds.map(
        lambda x: build_text(x, tokenizer),
        desc="format train",
        keep_in_memory=True,
        num_proc=args.num_proc,
    )
    eval_ds = eval_ds.map(
        lambda x: build_text(x, tokenizer),
        desc="format eval",
        keep_in_memory=True,
        num_proc=args.num_proc,
    )

    train_ds = train_ds.map(
        lambda x: add_length(x, tokenizer),
        desc="length train",
        num_proc=args.num_proc,
    )
    eval_ds = eval_ds.map(
        lambda x: add_length(x, tokenizer),
        desc="length eval",
        num_proc=args.num_proc,
    )

    before_train = len(train_ds)
    before_eval = len(eval_ds)
    train_ds = train_ds.filter(lambda x: x["length"] <= args.max_seq_len)
    eval_ds = eval_ds.filter(lambda x: x["length"] <= args.max_seq_len)
    print(f"after length filter train={before_train}->{len(train_ds)}", flush=True)
    print(f"after length filter eval={before_eval}->{len(eval_ds)}", flush=True)
    if len(train_ds) == 0:
        raise ValueError("All train rows were filtered out by max_seq_len. Increase --max_seq_len.")

    print("[4/5] Initializing trainer...", flush=True)
    cfg = SFTConfig(
        output_dir=args.output_dir,
        dataset_text_field="text",
        max_length=args.max_seq_len,
        packing=True,
        num_train_epochs=args.num_epochs,
        learning_rate=args.learning_rate,
        per_device_train_batch_size=args.per_device_train_batch_size,
        per_device_eval_batch_size=args.per_device_eval_batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        bf16=True,
        fp16=False,
        optim="adamw_8bit",
        lr_scheduler_type="cosine",
        warmup_steps=20,
        weight_decay=0.01,
        logging_steps=5,
        eval_strategy="steps",
        eval_steps=50,
        save_steps=args.save_steps,
        save_total_limit=3,
        report_to="none",
        dataloader_num_workers=8,
        dataset_num_proc=args.num_proc,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        eos_token="<|im_end|>",
        pad_token="<|im_end|>",
    )

    trainer = SFTTrainer(
        model=model,
        train_dataset=train_ds,
        eval_dataset=eval_ds,
        args=cfg,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=2)],
        **trainer_init_kwargs(SFTTrainer, tokenizer),
    )

    print("[5/5] Training...", flush=True)
    if args.auto_continue_mode == "warm_start_latest":
        trainer.train()
    else:
        trainer.train(resume_from_checkpoint=latest_checkpoint)

    trainer.model.save_pretrained(args.output_dir, safe_serialization=True)
    tokenizer.save_pretrained(args.output_dir)
    print(f"Saved model to {args.output_dir}", flush=True)


if __name__ == "__main__":
    main()
