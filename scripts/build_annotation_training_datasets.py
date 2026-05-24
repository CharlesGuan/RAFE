from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import pandas as pd
from datasets import Dataset, DatasetDict

PROJ_ROOT = Path(__file__).resolve().parents[1]
if str(PROJ_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJ_ROOT))

from rafe.project_paths import DATASET_DIR
from rafe.task13_dataset_common import (
    LABEL_ORDER,
    SYSTEM_AUDITOR,
    assign_fixed_split,
    build_prompt_text,
    coerce_confidence,
    normalize_label,
    parse_date_to_iso,
)


DEFAULT_EXPORT_ROOT = str(PROJ_ROOT / "artifacts" / "annotations" / "exports")
DEFAULT_SFT_OUTPUT = str(DATASET_DIR / "hf_cot_sft_from_annotations")
DEFAULT_DPO_OUTPUT = str(DATASET_DIR / "hf_cot_dpo_from_annotations")
DEFAULT_ACCEPTED_CONFIDENCE = 0.8


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Build SFT and DPO datasets from annotation export JSONL/CSV files."
    )
    parser.add_argument(
        "--annotation-export",
        default=DEFAULT_EXPORT_ROOT,
        help="Path to one annotation export file or a directory containing annotation exports.",
    )
    parser.add_argument(
        "--build",
        choices=["sft", "dpo", "both"],
        default="both",
        help="Which dataset family to build.",
    )
    parser.add_argument("--sft-output-dir", default=DEFAULT_SFT_OUTPUT)
    parser.add_argument("--dpo-output-dir", default=DEFAULT_DPO_OUTPUT)
    parser.add_argument(
        "--default-accepted-confidence",
        type=float,
        default=DEFAULT_ACCEPTED_CONFIDENCE,
        help="Confidence used when a human accepted label differs from the model label.",
    )
    return parser


def _iter_export_files(path: Path) -> list[Path]:
    if path.is_file():
        return [path]
    if not path.is_dir():
        raise FileNotFoundError(f"Annotation export path does not exist: {path}")

    files = sorted(path.glob("*_annotations.jsonl")) + sorted(path.glob("*_annotations.csv"))
    if not files:
        raise FileNotFoundError(f"No annotation export files found under {path}")
    return files


def _load_one_export(path: Path) -> pd.DataFrame:
    suffix = path.suffix.lower()
    if suffix == ".jsonl":
        rows = []
        with path.open("r", encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                rows.append(json.loads(line))
        return pd.DataFrame(rows)
    if suffix == ".csv":
        return pd.read_csv(path)
    raise ValueError(f"Unsupported annotation export format: {path}")


def load_annotation_exports(path: Path) -> pd.DataFrame:
    parts: list[pd.DataFrame] = []
    for export_path in _iter_export_files(path):
        part = _load_one_export(export_path)
        if part.empty:
            continue
        part["source_export_file"] = str(export_path)
        parts.append(part)

    if not parts:
        raise RuntimeError(f"No usable annotation rows found under {path}")

    df = pd.concat(parts, ignore_index=True)
    required = [
        "record_id",
        "ticker",
        "filing",
        "filing_date",
        "factor",
        "model_label",
        "model_confidence",
        "accepted_label",
    ]
    missing = [col for col in required if col not in df.columns]
    if missing:
        raise ValueError("Annotation export is missing required columns: " + ", ".join(missing))

    df["filing_date"] = df["filing_date"].astype(str).map(parse_date_to_iso)
    df = df[df["filing_date"].notna()].copy()
    df["accepted_label"] = df["accepted_label"].map(normalize_label)
    df["model_label"] = df["model_label"].map(normalize_label)
    df["model_confidence"] = df["model_confidence"].map(coerce_confidence)
    df["ticker"] = df["ticker"].astype(str).str.upper()
    df["filing"] = df["filing"].astype(str).str.upper()
    df["factor"] = df["factor"].astype(str)
    df["reasoning_chain"] = df.get("reasoning_chain", "").fillna("").astype(str)
    df["evidence_text"] = df.get("evidence_text", "").fillna("").astype(str)
    df["historical_context_text"] = df.get("historical_context_text", "").fillna("").astype(str)
    df["accepted_source"] = df.get("accepted_source", "").fillna("").astype(str)
    df["user_label"] = df.get("user_label", "").fillna("").astype(str)
    df["user_notes"] = df.get("user_notes", "").fillna("").astype(str)

    df = df[df["accepted_label"].isin(LABEL_ORDER)].copy()
    if df.empty:
        raise RuntimeError("No rows with accepted_label were found in the annotation exports.")

    df["year"] = df["filing_date"].str.slice(0, 4).astype(int)
    df["split"] = df["year"].map(assign_fixed_split)
    df = df[df["split"].notna()].copy()
    if df.empty:
        raise RuntimeError("No annotation rows landed in the current fixed train/validation/test split.")

    df = df.sort_values(["record_id", "source_export_file"]).drop_duplicates("record_id", keep="last")
    return df.reset_index(drop=True)


def build_user_prompt(row: pd.Series) -> str:
    evidence_text = row["evidence_text"].strip() or "No direct evidence extracted."
    history_text = row["historical_context_text"].strip()
    lines = [
        "Task: Auditor (1.3)",
        f"Ticker: {row['ticker']} | Filing: {row['filing']} | Date: {row['filing_date']}",
        f"Factor: {row['factor']}",
        "",
        "[Current Evidence]",
        evidence_text,
    ]
    if history_text:
        lines.extend(["[Historical Context]", history_text])
    lines.append("")
    lines.append("Output reasoning_chain, sentiment_label, and confidence_score for this factor.")
    return "\n".join(lines)


def build_reasoning(row: pd.Series, label: str) -> str:
    label = normalize_label(label)
    existing = row["reasoning_chain"].strip()
    if existing and label == row["model_label"]:
        return existing

    evidence_text = row["evidence_text"].strip()
    history_text = row["historical_context_text"].strip()
    direction = {
        "very_negative": "points to a strongly deteriorating setup",
        "negative": "leans negative versus prior context",
        "neutral": "looks broadly balanced versus prior context",
        "positive": "leans positive versus prior context",
        "very_positive": "points to a strongly improving setup",
    }[label]
    evidence_clause = evidence_text if evidence_text else "the current evidence excerpts are limited"
    if history_text:
        history_clause = "Historical context is available and should anchor the comparison."
    else:
        history_clause = "Historical context is limited, so the judgment should stay conservative."
    return (
        f"For {row['factor']}, {evidence_clause}. Relative to prior context, the evidence {direction}. "
        f"{history_clause} The conclusion should stay grounded in the filing details."
    )


def build_sft_response(row: pd.Series, label: str, confidence: float) -> str:
    payload = {
        "reasoning_chain": build_reasoning(row, label),
        "sentiment_label": normalize_label(label),
        "confidence_score": round(coerce_confidence(confidence), 4),
    }
    return json.dumps(payload, ensure_ascii=False, indent=2)


def format_thinking_response(reasoning: str, label: str, confidence: float) -> str:
    payload = {
        "sentiment_label": normalize_label(label),
        "confidence_score": round(coerce_confidence(confidence), 4),
    }
    return "<think>\n" + reasoning.strip() + "\n</think>\n" + json.dumps(payload, ensure_ascii=False)


def pick_wrong_label(label: str) -> str:
    label = normalize_label(label)
    idx = LABEL_ORDER.index(label)
    mirrored_idx = len(LABEL_ORDER) - 1 - idx
    wrong = LABEL_ORDER[mirrored_idx]
    if wrong == label:
        wrong = "positive" if label != "positive" else "negative"
    return wrong


def build_sft_dataset(df: pd.DataFrame, output_dir: Path, default_accepted_confidence: float) -> None:
    rows = {"train": [], "validation": [], "test": []}
    for row in df.itertuples(index=False):
        accepted_conf = (
            getattr(row, "model_confidence")
            if getattr(row, "accepted_label") == getattr(row, "model_label")
            else default_accepted_confidence
        )
        prompt = build_user_prompt(pd.Series(row._asdict()))
        assistant = build_sft_response(pd.Series(row._asdict()), getattr(row, "accepted_label"), accepted_conf)
        rows[getattr(row, "split")].append(
            {
                "messages": [
                    {"role": "system", "content": SYSTEM_AUDITOR},
                    {"role": "user", "content": prompt},
                    {"role": "assistant", "content": assistant},
                ],
                "task": "task13_auditor_annotation_sft",
                "ticker": getattr(row, "ticker"),
                "form": getattr(row, "filing"),
                "report_date": getattr(row, "filing_date"),
                "parsed_report_date": getattr(row, "filing_date"),
                "year": getattr(row, "year"),
                "factor": getattr(row, "factor"),
                "teacher_label": getattr(row, "model_label"),
                "accepted_label": getattr(row, "accepted_label"),
                "accepted_source": getattr(row, "accepted_source"),
                "teacher_confidence": getattr(row, "model_confidence"),
                "source_record_id": getattr(row, "record_id"),
                "source_export_file": getattr(row, "source_export_file"),
            }
        )
    output_dir.mkdir(parents=True, exist_ok=True)
    materialized = {split: Dataset.from_list(items) for split, items in rows.items() if items}
    if not materialized:
        raise RuntimeError("No non-empty splits were produced for the annotation-derived SFT dataset.")
    DatasetDict(materialized).save_to_disk(str(output_dir))
    logging.info(
        "Saved annotation-derived SFT dataset to %s | train=%d validation=%d test=%d",
        output_dir,
        len(rows["train"]),
        len(rows["validation"]),
        len(rows["test"]),
    )


def build_dpo_dataset(df: pd.DataFrame, output_dir: Path, default_accepted_confidence: float) -> None:
    rows = {"train": [], "validation": [], "test": []}
    for row in df.itertuples(index=False):
        row_dict = pd.Series(row._asdict())
        prompt = build_prompt_text(SYSTEM_AUDITOR, build_user_prompt(row_dict))
        accepted_label = getattr(row, "accepted_label")
        model_label = getattr(row, "model_label")
        accepted_conf = getattr(row, "model_confidence") if accepted_label == model_label else default_accepted_confidence
        chosen = format_thinking_response(
            build_reasoning(row_dict, accepted_label),
            accepted_label,
            accepted_conf,
        )

        if model_label != accepted_label:
            rejected = format_thinking_response(
                build_reasoning(row_dict, model_label),
                model_label,
                getattr(row, "model_confidence"),
            )
            preference_source = "accepted_over_model"
        else:
            wrong_label = pick_wrong_label(accepted_label)
            rejected = format_thinking_response(
                build_reasoning(row_dict, wrong_label),
                wrong_label,
                min(0.55, default_accepted_confidence),
            )
            preference_source = "accepted_over_synthetic_wrong_label"

        rows[getattr(row, "split")].append(
            {
                "prompt": prompt,
                "chosen": chosen,
                "rejected": rejected,
                "ticker": getattr(row, "ticker"),
                "form": getattr(row, "filing"),
                "report_date": getattr(row, "filing_date"),
                "parsed_report_date": getattr(row, "filing_date"),
                "year": getattr(row, "year"),
                "factor": getattr(row, "factor"),
                "teacher_label": model_label,
                "accepted_label": accepted_label,
                "teacher_confidence": getattr(row, "model_confidence"),
                "preference_source": preference_source,
                "accepted_source": getattr(row, "accepted_source"),
                "source_record_id": getattr(row, "record_id"),
                "source_export_file": getattr(row, "source_export_file"),
            }
        )
    output_dir.mkdir(parents=True, exist_ok=True)
    materialized = {split: Dataset.from_list(items) for split, items in rows.items() if items}
    if not materialized:
        raise RuntimeError("No non-empty splits were produced for the annotation-derived DPO dataset.")
    DatasetDict(materialized).save_to_disk(str(output_dir))
    logging.info(
        "Saved annotation-derived DPO dataset to %s | train=%d validation=%d test=%d",
        output_dir,
        len(rows["train"]),
        len(rows["validation"]),
        len(rows["test"]),
    )


def main() -> None:
    args = build_arg_parser().parse_args()
    logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s")
    df = load_annotation_exports(Path(args.annotation_export))
    logging.info("Loaded %d accepted annotation rows", len(df))

    if args.build in {"sft", "both"}:
        build_sft_dataset(
            df,
            output_dir=Path(args.sft_output_dir),
            default_accepted_confidence=args.default_accepted_confidence,
        )
    if args.build in {"dpo", "both"}:
        build_dpo_dataset(
            df,
            output_dir=Path(args.dpo_output_dir),
            default_accepted_confidence=args.default_accepted_confidence,
        )


if __name__ == "__main__":
    main()
