from __future__ import annotations

import csv
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

ALLOWED_LABELS = ["very_negative", "negative", "neutral", "positive", "very_positive"]


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def load_json(path: Path) -> Dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _safe_stem(path: Path) -> str:
    return path.name.replace("_TASK13_AUDIT.json", "")


def _annotation_path(annotation_root: Path, ticker: str, filing_date: str) -> Path:
    clean_ticker = str(ticker or "UNKNOWN").upper()
    clean_date = str(filing_date or "unknown_date")
    return annotation_root / clean_ticker / f"{clean_date}_TASK13_ANNOTATIONS.json"


def load_all_audit_files(data_root: Path) -> List[Dict[str, Any]]:
    """Load and flatten every Task13 audit factor into row-level records."""
    records: List[Dict[str, Any]] = []
    for audit_path in sorted(data_root.glob("*/*_TASK13_AUDIT.json")):
        try:
            payload = load_json(audit_path)
        except Exception:
            continue
        metadata = payload.get("metadata", {}) or {}
        ticker = str(metadata.get("ticker") or audit_path.parent.name).upper()
        filing = str(metadata.get("filing") or "")
        report_date = str(metadata.get("report_date") or "")
        year = metadata.get("year")
        sector = str(metadata.get("sector") or "")
        for idx, factor_audit in enumerate(payload.get("factor_audits", []) or []):
            factor = str(factor_audit.get("factor") or "").strip()
            if not factor:
                continue
            audit_result = factor_audit.get("audit_result", {}) or {}
            model_label = str(audit_result.get("sentiment_label") or "neutral")
            model_confidence = float(audit_result.get("confidence_score") or 0.0)
            record_id = f"{_safe_stem(audit_path)}::{idx}::{factor}"
            records.append(
                {
                    "record_id": record_id,
                    "source_audit_file": str(audit_path),
                    "source_stem": _safe_stem(audit_path),
                    "ticker": ticker,
                    "filing": filing,
                    "report_date": report_date,
                    "year": year,
                    "sector": sector,
                    "factor_index": idx,
                    "factor": factor,
                    "reasoning_chain": str(audit_result.get("reasoning_chain") or ""),
                    "model_label": model_label,
                    "model_confidence": model_confidence,
                    "evidence_used": factor_audit.get("evidence_used", []) or [],
                    "historical_context": factor_audit.get("historical_context", []) or [],
                }
            )
    records.sort(
        key=lambda r: (
            r["ticker"],
            r["report_date"] or "",
            r["source_stem"],
            r["factor"],
        )
    )
    return records


def load_annotations(
    annotation_root: Path, ticker: str, filing_date: str
) -> Optional[Dict[str, Any]]:
    path = _annotation_path(annotation_root, ticker, filing_date)
    if not path.exists():
        return None
    try:
        return load_json(path)
    except Exception:
        return None


def save_annotations(
    annotation_root: Path,
    ticker: str,
    filing_date: str,
    data: Dict[str, Any],
) -> Path:
    path = _annotation_path(annotation_root, ticker, filing_date)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def get_annotation_status(factor_id: str, annotations: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    for item in annotations.get("factor_annotations", []) or []:
        if str(item.get("factor_id")) == factor_id:
            return item
    return None


def ensure_annotation_doc(
    *,
    source_audit_file: str,
    annotator_id: str,
    existing: Optional[Dict[str, Any]],
) -> Dict[str, Any]:
    if existing:
        return existing
    return {
        "schema_version": "annotations-v1",
        "source_audit_file": source_audit_file,
        "annotated_at": utc_now_iso(),
        "annotator_id": annotator_id or "default",
        "factor_annotations": [],
    }


def upsert_factor_annotation(
    annotations: Dict[str, Any],
    factor_payload: Dict[str, Any],
) -> Dict[str, Any]:
    rows = annotations.setdefault("factor_annotations", [])
    factor_id = str(factor_payload.get("factor_id"))
    replaced = False
    for idx, item in enumerate(rows):
        if str(item.get("factor_id")) == factor_id:
            rows[idx] = factor_payload
            replaced = True
            break
    if not replaced:
        rows.append(factor_payload)
    annotations["annotated_at"] = utc_now_iso()
    return annotations


def summarize_progress(
    records: List[Dict[str, Any]], ann_index: Dict[Tuple[str, str], Dict[str, Any]]
) -> Dict[str, int]:
    total = len(records)
    annotated = 0
    mismatches = 0
    accepted = 0
    for r in records:
        key = (r["ticker"], r["report_date"])
        doc = ann_index.get(key) or {}
        row = get_annotation_status(r["record_id"], doc) if doc else None
        if not row:
            continue
        annotated += 1
        if str(row.get("user_label")) and str(row.get("user_label")) != str(r.get("model_label")):
            mismatches += 1
        if str(row.get("accepted_label")):
            accepted += 1
    return {
        "total": total,
        "annotated": annotated,
        "unannotated": max(total - annotated, 0),
        "mismatches": mismatches,
        "accepted": accepted,
    }


def filter_records(
    records: List[Dict[str, Any]],
    ann_index: Dict[Tuple[str, str], Dict[str, Any]],
    *,
    ticker: str,
    filing_date: str,
    factor_query: str,
    conf_range: Tuple[float, float],
    unannotated_only: bool,
    mismatches_only: bool,
    unaccepted_only: bool,
) -> List[Dict[str, Any]]:
    query = (factor_query or "").strip().lower()
    out: List[Dict[str, Any]] = []
    conf_min, conf_max = conf_range
    for r in records:
        if ticker and ticker != "ALL" and r["ticker"] != ticker:
            continue
        if filing_date and filing_date != "ALL" and r["report_date"] != filing_date:
            continue
        if query and query not in r["factor"].lower():
            continue
        if r["model_confidence"] < conf_min or r["model_confidence"] > conf_max:
            continue
        doc = ann_index.get((r["ticker"], r["report_date"])) or {}
        ann = get_annotation_status(r["record_id"], doc) if doc else None
        if unannotated_only and ann:
            continue
        if mismatches_only:
            if not ann:
                continue
            if str(ann.get("user_label", "")) == str(r.get("model_label", "")):
                continue
        if unaccepted_only:
            if not ann or not ann.get("user_label"):
                continue
            if ann.get("accepted_label"):
                continue
        out.append(r)
    return out


def export_annotations_jsonl(
    *,
    records: List[Dict[str, Any]],
    ann_index: Dict[Tuple[str, str], Dict[str, Any]],
    export_path: Path,
    accepted_only: bool,
) -> int:
    export_path.parent.mkdir(parents=True, exist_ok=True)
    written = 0
    with export_path.open("w", encoding="utf-8") as f:
        for r in records:
            ann_doc = ann_index.get((r["ticker"], r["report_date"])) or {}
            ann = get_annotation_status(r["record_id"], ann_doc) if ann_doc else None
            if not ann:
                continue
            accepted_label = ann.get("accepted_label")
            if accepted_only and not accepted_label:
                continue
            payload = {
                "record_id": r["record_id"],
                "ticker": r["ticker"],
                "filing": r["filing"],
                "filing_date": r["report_date"],
                "factor": r["factor"],
                "evidence_text": " ".join(
                    str(e.get("original_quote", "")).strip()
                    for e in (r.get("evidence_used") or [])
                ).strip(),
                "historical_context_text": " ".join(
                    str(h.get("fact", "")).strip() for h in (r.get("historical_context") or [])
                ).strip(),
                "reasoning_chain": r["reasoning_chain"],
                "model_label": r["model_label"],
                "model_confidence": r["model_confidence"],
                "user_label": ann.get("user_label"),
                "accepted_label": accepted_label,
                "accepted_source": ann.get("accepted_source"),
                "user_notes": ann.get("notes", ""),
                "annotated_at": ann.get("annotated_at"),
            }
            f.write(json.dumps(payload, ensure_ascii=False) + "\n")
            written += 1
    return written


def export_annotations_csv(
    *,
    records: List[Dict[str, Any]],
    ann_index: Dict[Tuple[str, str], Dict[str, Any]],
    export_path: Path,
    accepted_only: bool,
) -> int:
    export_path.parent.mkdir(parents=True, exist_ok=True)
    headers = [
        "record_id",
        "ticker",
        "filing",
        "filing_date",
        "factor",
        "evidence_text",
        "historical_context_text",
        "reasoning_chain",
        "model_label",
        "model_confidence",
        "user_label",
        "accepted_label",
        "accepted_source",
        "user_notes",
        "annotated_at",
    ]
    rows: List[Dict[str, Any]] = []
    for r in records:
        ann_doc = ann_index.get((r["ticker"], r["report_date"])) or {}
        ann = get_annotation_status(r["record_id"], ann_doc) if ann_doc else None
        if not ann:
            continue
        accepted_label = ann.get("accepted_label")
        if accepted_only and not accepted_label:
            continue
        rows.append(
            {
                "record_id": r["record_id"],
                "ticker": r["ticker"],
                "filing": r["filing"],
                "filing_date": r["report_date"],
                "factor": r["factor"],
                "evidence_text": " ".join(
                    str(e.get("original_quote", "")).strip()
                    for e in (r.get("evidence_used") or [])
                ).strip(),
                "historical_context_text": " ".join(
                    str(h.get("fact", "")).strip() for h in (r.get("historical_context") or [])
                ).strip(),
                "reasoning_chain": r["reasoning_chain"],
                "model_label": r["model_label"],
                "model_confidence": r["model_confidence"],
                "user_label": ann.get("user_label"),
                "accepted_label": accepted_label,
                "accepted_source": ann.get("accepted_source"),
                "user_notes": ann.get("notes", ""),
                "annotated_at": ann.get("annotated_at"),
            }
        )
    with export_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=headers)
        writer.writeheader()
        writer.writerows(rows)
    return len(rows)
