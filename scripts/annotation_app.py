#!/usr/bin/env python3
"""
Gradio app for human annotation of Task 1.3 audit outputs.
"""

from __future__ import annotations

import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import gradio as gr
import typer
from loguru import logger

PROJ_ROOT = Path(__file__).resolve().parents[1]
if str(PROJ_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJ_ROOT))

from rafe.annotation_utils import (
    ALLOWED_LABELS,
    ensure_annotation_doc,
    export_annotations_csv,
    export_annotations_jsonl,
    filter_records,
    get_annotation_status,
    load_all_audit_files,
    load_annotations,
    save_annotations,
    summarize_progress,
    upsert_factor_annotation,
    utc_now_iso,
)
from rafe.project_paths import ANNOTATION_DIR, ANNOTATION_EXPORT_DIR, EXTRACT_DIR

app = typer.Typer(help="Launch the Task13 human annotation Gradio app.")


def _ann_key(ticker: str, report_date: str) -> Tuple[str, str]:
    return (str(ticker), str(report_date))


class AppStore:
    def __init__(self, data_root: Path, annotation_root: Path, export_root: Path, annotator_id: str):
        self.data_root = data_root
        self.annotation_root = annotation_root
        self.export_root = export_root
        self.annotator_id = annotator_id
        self.records: List[Dict[str, Any]] = []
        self.annotations: Dict[Tuple[str, str], Dict[str, Any]] = {}

    def reload(self) -> None:
        self.records = load_all_audit_files(self.data_root)
        self.annotations = {}
        seen_keys = {(r["ticker"], r["report_date"]) for r in self.records}
        for ticker, report_date in seen_keys:
            doc = load_annotations(self.annotation_root, ticker, report_date)
            if doc:
                self.annotations[_ann_key(ticker, report_date)] = doc
        logger.info(f"Loaded {len(self.records)} factor audit records.")

    def _record_by_id(self, record_id: str) -> Optional[Dict[str, Any]]:
        for r in self.records:
            if r["record_id"] == record_id:
                return r
        return None

    def _annotation_for_record(self, record: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        doc = self.annotations.get(_ann_key(record["ticker"], record["report_date"]))
        if not doc:
            return None
        return get_annotation_status(record["record_id"], doc)

    def _save_record_annotation(self, record: Dict[str, Any], factor_payload: Dict[str, Any]) -> Path:
        key = _ann_key(record["ticker"], record["report_date"])
        existing = self.annotations.get(key)
        doc = ensure_annotation_doc(
            source_audit_file=record["source_audit_file"],
            annotator_id=self.annotator_id,
            existing=existing,
        )
        upsert_factor_annotation(doc, factor_payload)
        out_path = save_annotations(
            self.annotation_root,
            record["ticker"],
            record["report_date"],
            doc,
        )
        self.annotations[key] = doc
        return out_path

    def ticker_choices(self) -> List[str]:
        vals = sorted({r["ticker"] for r in self.records})
        return ["ALL", *vals]

    def filing_date_choices(self, ticker: str) -> List[str]:
        if ticker == "ALL":
            vals = sorted({r["report_date"] for r in self.records if r["report_date"]})
        else:
            vals = sorted({r["report_date"] for r in self.records if r["ticker"] == ticker and r["report_date"]})
        return ["ALL", *vals]

    def filtered_ids(
        self,
        *,
        ticker: str,
        filing_date: str,
        factor_query: str,
        conf_min: float,
        conf_max: float,
        unannotated_only: bool,
        mismatches_only: bool,
        unaccepted_only: bool,
    ) -> List[str]:
        rows = filter_records(
            self.records,
            self.annotations,
            ticker=ticker,
            filing_date=filing_date,
            factor_query=factor_query,
            conf_range=(conf_min, conf_max),
            unannotated_only=unannotated_only,
            mismatches_only=mismatches_only,
            unaccepted_only=unaccepted_only,
        )
        return [r["record_id"] for r in rows]

    def progress_text(self, filtered_ids: List[str]) -> str:
        selected = [self._record_by_id(rid) for rid in filtered_ids]
        selected_records = [r for r in selected if r is not None]
        if not selected_records:
            return "No records match the current filters."
        summary = summarize_progress(selected_records, self.annotations)
        pct = (summary["annotated"] / max(summary["total"], 1)) * 100.0
        return (
            f"Total: {summary['total']} | Annotated: {summary['annotated']} | "
            f"Unannotated: {summary['unannotated']} | Mismatches: {summary['mismatches']} | "
            f"Accepted: {summary['accepted']} | Completion: {pct:.1f}%"
        )

    def render_record(self, filtered_ids: List[str], idx: int) -> Dict[str, Any]:
        if not filtered_ids:
            return {
                "index_text": "0 / 0",
                "factor_md": "### No factor selected",
                "meta_md": "No records match the current filters.",
                "rationale_text": "",
                "evidence_md": "",
                "historical_md": "",
                "model_md": "",
                "user_label": None,
                "notes": "",
                "accept_source": "accept_user",
                "custom_label": "neutral",
                "review_model_md": "",
                "review_user_md": "",
                "record_selector_value": None,
            }
        idx = max(0, min(idx, len(filtered_ids) - 1))
        record = self._record_by_id(filtered_ids[idx])
        if record is None:
            return self.render_record([], 0)
        ann = self._annotation_for_record(record) or {}
        evidence_lines = []
        for e in record.get("evidence_used", []):
            conf = e.get("relevance_confidence")
            evidence_lines.append(
                f"- ({conf}) {str(e.get('original_quote', '')).strip() or '[no quote]'}"
            )
        hist_lines = []
        for h in record.get("historical_context", []):
            hist_lines.append(
                f"- {h.get('report_date', '')} {h.get('filing', '')}: {str(h.get('fact', '')).strip()}"
            )
        user_label = ann.get("user_label")
        accepted_source = ann.get("accepted_source", "accept_user")
        accepted_label = ann.get("accepted_label")
        model_md = (
            f"**Model label:** `{record['model_label']}`  \n"
            f"**Model confidence:** `{record['model_confidence']:.2f}`"
        )
        review_user_md = (
            f"**User label:** `{user_label or 'N/A'}`  \n"
            f"**Accepted label:** `{accepted_label or 'N/A'}`  \n"
            f"**Accepted source:** `{accepted_source or 'N/A'}`  \n"
            f"**Notes:** {ann.get('notes', '') or 'N/A'}  \n"
            f"**Annotated at:** `{ann.get('annotated_at', 'N/A')}`"
        )
        return {
            "index_text": f"{idx + 1} / {len(filtered_ids)}",
            "factor_md": f"### {record['factor']}",
            "meta_md": (
                f"**Ticker:** `{record['ticker']}` | **Filing:** `{record['filing']}` | "
                f"**Date:** `{record['report_date']}` | **Year:** `{record['year']}` | "
                f"**Sector:** `{record['sector']}`"
            ),
            "rationale_text": record["reasoning_chain"],
            "evidence_md": "\n".join(evidence_lines) if evidence_lines else "No evidence entries.",
            "historical_md": "\n".join(hist_lines) if hist_lines else "No historical context entries.",
            "model_md": model_md,
            "user_label": user_label,
            "notes": ann.get("notes", ""),
            "accept_source": accepted_source,
            "custom_label": accepted_label or "neutral",
            "review_model_md": model_md + f"\n\n{record['reasoning_chain'][:800]}",
            "review_user_md": review_user_md,
            "record_selector_value": filtered_ids[idx],
        }


def _selector_choices(store: AppStore, filtered_ids: List[str]) -> List[Tuple[str, str]]:
    out: List[Tuple[str, str]] = []
    for rid in filtered_ids:
        r = store._record_by_id(rid)
        if not r:
            continue
        label = f"{r['ticker']} {r['report_date']} | {r['factor']}"
        out.append((label, rid))
    return out


def _build_gradio_app(store: AppStore) -> gr.Blocks:
    store.reload()

    def update_filing_dates(ticker: str):
        return gr.update(choices=store.filing_date_choices(ticker), value="ALL")

    def apply_filters(
        ticker: str,
        filing_date: str,
        factor_query: str,
        conf_min: float,
        conf_max: float,
        unannotated_only: bool,
        mismatches_only: bool,
        unaccepted_only: bool,
    ):
        ids = store.filtered_ids(
            ticker=ticker,
            filing_date=filing_date,
            factor_query=factor_query,
            conf_min=float(conf_min),
            conf_max=float(conf_max),
            unannotated_only=unannotated_only,
            mismatches_only=mismatches_only,
            unaccepted_only=unaccepted_only,
        )
        rendered = store.render_record(ids, 0)
        return (
            ids,
            0,
            store.progress_text(ids),
            gr.update(choices=_selector_choices(store, ids), value=rendered["record_selector_value"]),
            rendered["index_text"],
            rendered["factor_md"],
            rendered["meta_md"],
            rendered["rationale_text"],
            rendered["evidence_md"],
            rendered["historical_md"],
            rendered["model_md"],
            rendered["user_label"],
            rendered["notes"],
            rendered["accept_source"],
            rendered["custom_label"],
            rendered["review_model_md"],
            rendered["review_user_md"],
        )

    def nav(ids: List[str], idx: int, delta: int):
        if not ids:
            rendered = store.render_record([], 0)
            return (
                0,
                gr.update(value=rendered["record_selector_value"]),
                rendered["index_text"],
                rendered["factor_md"],
                rendered["meta_md"],
                rendered["rationale_text"],
                rendered["evidence_md"],
                rendered["historical_md"],
                rendered["model_md"],
                rendered["user_label"],
                rendered["notes"],
                rendered["accept_source"],
                rendered["custom_label"],
                rendered["review_model_md"],
                rendered["review_user_md"],
            )
        new_idx = max(0, min(int(idx) + int(delta), len(ids) - 1))
        rendered = store.render_record(ids, new_idx)
        return (
            new_idx,
            gr.update(value=rendered["record_selector_value"]),
            rendered["index_text"],
            rendered["factor_md"],
            rendered["meta_md"],
            rendered["rationale_text"],
            rendered["evidence_md"],
            rendered["historical_md"],
            rendered["model_md"],
            rendered["user_label"],
            rendered["notes"],
            rendered["accept_source"],
            rendered["custom_label"],
            rendered["review_model_md"],
            rendered["review_user_md"],
        )

    def jump(ids: List[str], selected_record_id: str):
        if not ids or not selected_record_id or selected_record_id not in ids:
            return nav(ids, 0, 0)
        idx = ids.index(selected_record_id)
        return nav(ids, idx, 0)

    def save_user_label(ids: List[str], idx: int, user_label: str, notes: str):
        if not ids:
            return "No filtered record to save.", store.progress_text(ids)
        current_idx = max(0, min(int(idx), len(ids) - 1))
        record = store._record_by_id(ids[current_idx])
        if not record:
            return "Could not resolve the selected record.", store.progress_text(ids)
        if user_label not in ALLOWED_LABELS:
            return f"Invalid label: {user_label}", store.progress_text(ids)
        existing = store._annotation_for_record(record) or {}
        payload = {
            "factor_id": record["record_id"],
            "factor": record["factor"],
            "model_label": record["model_label"],
            "model_confidence": record["model_confidence"],
            "user_label": user_label,
            "accepted_label": existing.get("accepted_label"),
            "accepted_source": existing.get("accepted_source"),
            "notes": notes or "",
            "annotated_at": utc_now_iso(),
        }
        out_path = store._save_record_annotation(record, payload)
        return f"Saved annotation to `{out_path}`", store.progress_text(ids)

    def save_acceptance(ids: List[str], idx: int, accept_source: str, custom_label: str):
        if not ids:
            return "No filtered record to save.", store.progress_text(ids)
        current_idx = max(0, min(int(idx), len(ids) - 1))
        record = store._record_by_id(ids[current_idx])
        if not record:
            return "Could not resolve the selected record.", store.progress_text(ids)
        existing = store._annotation_for_record(record) or {}
        user_label = existing.get("user_label")
        accepted_label: Optional[str] = None
        if accept_source == "accept_model":
            accepted_label = record["model_label"]
        elif accept_source == "accept_user":
            if user_label not in ALLOWED_LABELS:
                return "User label is required before accepting user labeling.", store.progress_text(ids)
            accepted_label = user_label
        elif accept_source == "custom":
            if custom_label not in ALLOWED_LABELS:
                return "Custom accepted label must be valid.", store.progress_text(ids)
            accepted_label = custom_label
        payload = {
            "factor_id": record["record_id"],
            "factor": record["factor"],
            "model_label": record["model_label"],
            "model_confidence": record["model_confidence"],
            "user_label": user_label,
            "accepted_label": accepted_label,
            "accepted_source": accept_source,
            "notes": existing.get("notes", ""),
            "annotated_at": utc_now_iso(),
        }
        out_path = store._save_record_annotation(record, payload)
        return f"Saved acceptance to `{out_path}`", store.progress_text(ids)

    def refresh_data():
        store.reload()
        tickers = store.ticker_choices()
        return (
            gr.update(choices=tickers, value="ALL"),
            gr.update(choices=tickers, value="ALL"),
            store.progress_text([]),
            "Reloaded audit files and annotations.",
        )

    def run_export(ticker: str, accepted_only: bool, export_format: str):
        ids = store.filtered_ids(
            ticker=ticker,
            filing_date="ALL",
            factor_query="",
            conf_min=0.0,
            conf_max=1.0,
            unannotated_only=False,
            mismatches_only=False,
            unaccepted_only=False,
        )
        rows = [store._record_by_id(rid) for rid in ids]
        records = [r for r in rows if r is not None]
        ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        fmt = export_format.lower()
        if fmt == "jsonl":
            out_path = store.export_root / f"{ts}_annotations.jsonl"
            count = export_annotations_jsonl(
                records=records,
                ann_index=store.annotations,
                export_path=out_path,
                accepted_only=accepted_only,
            )
        else:
            out_path = store.export_root / f"{ts}_annotations.csv"
            count = export_annotations_csv(
                records=records,
                ann_index=store.annotations,
                export_path=out_path,
                accepted_only=accepted_only,
            )
        return f"Exported {count} rows to `{out_path}`"

    with gr.Blocks(title="Task13 Factor Annotation Tool") as demo:
        gr.Markdown("# Task13 Factor Annotation Tool")
        gr.Markdown(
            "Assign human labels, compare against model outputs, and export accepted training rows."
        )

        filtered_ids = gr.State([])
        current_idx = gr.State(0)
        annot_unaccepted_state = gr.State(False)
        prev_delta = gr.State(-1)
        next_delta = gr.State(1)

        with gr.Row():
            reload_button = gr.Button("Reload Data")
            reload_status = gr.Markdown("")

        with gr.Tabs():
            with gr.Tab("Annotate"):
                with gr.Row():
                    with gr.Column(scale=1):
                        annot_ticker = gr.Dropdown(
                            label="Ticker",
                            choices=store.ticker_choices(),
                            value="ALL",
                        )
                        annot_filing_date = gr.Dropdown(
                            label="Filing date",
                            choices=["ALL"],
                            value="ALL",
                        )
                        annot_factor_query = gr.Textbox(label="Factor contains", value="")
                        annot_conf_min = gr.Slider(
                            label="Model confidence min",
                            minimum=0.0,
                            maximum=1.0,
                            step=0.01,
                            value=0.0,
                        )
                        annot_conf_max = gr.Slider(
                            label="Model confidence max",
                            minimum=0.0,
                            maximum=1.0,
                            step=0.01,
                            value=1.0,
                        )
                        annot_unannotated_only = gr.Checkbox(label="Show unannotated only", value=False)
                        annot_mismatch_only = gr.Checkbox(label="Show mismatches only", value=False)
                        annot_apply = gr.Button("Apply Filters")
                    with gr.Column(scale=2):
                        progress_md = gr.Markdown("Use filters and click Apply Filters.")
                        record_selector = gr.Dropdown(
                            label="Jump to factor",
                            choices=[],
                            value=None,
                            allow_custom_value=False,
                        )
                        with gr.Row():
                            prev_btn = gr.Button("Previous")
                            next_btn = gr.Button("Next")
                            index_md = gr.Markdown("0 / 0")
                        factor_md = gr.Markdown("### No factor selected")
                        meta_md = gr.Markdown("")
                        model_md = gr.Markdown("")
                        rationale_text = gr.Textbox(label="Rationale", lines=10, interactive=False)
                        evidence_md = gr.Markdown("")
                        historical_md = gr.Markdown("")
                        user_label = gr.Radio(ALLOWED_LABELS, label="Your sentiment label")
                        notes = gr.Textbox(label="Notes", lines=4)
                        save_annot_btn = gr.Button("Save Annotation")
                        save_annot_status = gr.Markdown("")

            with gr.Tab("Review"):
                with gr.Row():
                    with gr.Column(scale=1):
                        review_ticker = gr.Dropdown(
                            label="Ticker",
                            choices=store.ticker_choices(),
                            value="ALL",
                        )
                        review_filing_date = gr.Dropdown(
                            label="Filing date",
                            choices=["ALL"],
                            value="ALL",
                        )
                        review_factor_query = gr.Textbox(label="Factor contains", value="")
                        review_conf_min = gr.Slider(
                            label="Model confidence min",
                            minimum=0.0,
                            maximum=1.0,
                            step=0.01,
                            value=0.0,
                        )
                        review_conf_max = gr.Slider(
                            label="Model confidence max",
                            minimum=0.0,
                            maximum=1.0,
                            step=0.01,
                            value=1.0,
                        )
                        review_unannotated_only = gr.Checkbox(label="Show unannotated only", value=False)
                        review_mismatch_only = gr.Checkbox(label="Show mismatches only", value=True)
                        review_unaccepted_only = gr.Checkbox(label="Show unaccepted only", value=True)
                        review_apply = gr.Button("Apply Review Filters")
                    with gr.Column(scale=2):
                        review_model_md = gr.Markdown("**Model prediction:**")
                        review_user_md = gr.Markdown("**User labeling:**")
                        accept_source = gr.Radio(
                            [
                                ("Accept Model", "accept_model"),
                                ("Accept User", "accept_user"),
                                ("Custom", "custom"),
                            ],
                            label="Choose accepted label source",
                            value="accept_user",
                        )
                        custom_label = gr.Radio(ALLOWED_LABELS, label="Custom accepted label", value="neutral")
                        save_accept_btn = gr.Button("Save Acceptance")
                        save_accept_status = gr.Markdown("")

            with gr.Tab("Export"):
                export_ticker = gr.Dropdown(
                    label="Ticker scope",
                    choices=store.ticker_choices(),
                    value="ALL",
                )
                export_accepted_only = gr.Checkbox(
                    label="Only export accepted labels",
                    value=True,
                )
                export_format = gr.Radio(["jsonl", "csv"], label="Export format", value="jsonl")
                export_btn = gr.Button("Export")
                export_status = gr.Markdown("")

        annot_ticker.change(update_filing_dates, inputs=[annot_ticker], outputs=[annot_filing_date])
        review_ticker.change(update_filing_dates, inputs=[review_ticker], outputs=[review_filing_date])

        annot_apply.click(
            fn=apply_filters,
            inputs=[
                annot_ticker,
                annot_filing_date,
                annot_factor_query,
                annot_conf_min,
                annot_conf_max,
                annot_unannotated_only,
                annot_mismatch_only,
                annot_unaccepted_state,
            ],
            outputs=[
                filtered_ids,
                current_idx,
                progress_md,
                record_selector,
                index_md,
                factor_md,
                meta_md,
                rationale_text,
                evidence_md,
                historical_md,
                model_md,
                user_label,
                notes,
                accept_source,
                custom_label,
                review_model_md,
                review_user_md,
            ],
        )

        review_apply.click(
            fn=apply_filters,
            inputs=[
                review_ticker,
                review_filing_date,
                review_factor_query,
                review_conf_min,
                review_conf_max,
                review_unannotated_only,
                review_mismatch_only,
                review_unaccepted_only,
            ],
            outputs=[
                filtered_ids,
                current_idx,
                progress_md,
                record_selector,
                index_md,
                factor_md,
                meta_md,
                rationale_text,
                evidence_md,
                historical_md,
                model_md,
                user_label,
                notes,
                accept_source,
                custom_label,
                review_model_md,
                review_user_md,
            ],
        )

        prev_btn.click(
            fn=nav,
            inputs=[filtered_ids, current_idx, prev_delta],
            outputs=[
                current_idx,
                record_selector,
                index_md,
                factor_md,
                meta_md,
                rationale_text,
                evidence_md,
                historical_md,
                model_md,
                user_label,
                notes,
                accept_source,
                custom_label,
                review_model_md,
                review_user_md,
            ],
        )
        next_btn.click(
            fn=nav,
            inputs=[filtered_ids, current_idx, next_delta],
            outputs=[
                current_idx,
                record_selector,
                index_md,
                factor_md,
                meta_md,
                rationale_text,
                evidence_md,
                historical_md,
                model_md,
                user_label,
                notes,
                accept_source,
                custom_label,
                review_model_md,
                review_user_md,
            ],
        )
        record_selector.change(
            fn=jump,
            inputs=[filtered_ids, record_selector],
            outputs=[
                current_idx,
                record_selector,
                index_md,
                factor_md,
                meta_md,
                rationale_text,
                evidence_md,
                historical_md,
                model_md,
                user_label,
                notes,
                accept_source,
                custom_label,
                review_model_md,
                review_user_md,
            ],
        )

        save_annot_btn.click(
            fn=save_user_label,
            inputs=[filtered_ids, current_idx, user_label, notes],
            outputs=[save_annot_status, progress_md],
        )
        save_accept_btn.click(
            fn=save_acceptance,
            inputs=[filtered_ids, current_idx, accept_source, custom_label],
            outputs=[save_accept_status, progress_md],
        )
        export_btn.click(
            fn=run_export,
            inputs=[export_ticker, export_accepted_only, export_format],
            outputs=[export_status],
        )

        reload_button.click(
            fn=refresh_data,
            inputs=[],
            outputs=[annot_ticker, review_ticker, progress_md, reload_status],
        )

    return demo


@app.command()
def main(
    data_root: Path = typer.Option(
        EXTRACT_DIR,
        "--data-root",
        help="Root directory containing Task13 audit outputs.",
    ),
    annotation_root: Path = typer.Option(
        ANNOTATION_DIR,
        "--annotation-root",
        help="Directory where human annotation files are stored.",
    ),
    export_root: Path = typer.Option(
        ANNOTATION_EXPORT_DIR,
        "--export-root",
        help="Directory where exports are written.",
    ),
    annotator_id: str = typer.Option("default", "--annotator-id", help="Annotator identifier."),
    host: str = typer.Option("127.0.0.1", "--host", help="Host interface."),
    port: int = typer.Option(7860, "--port", help="Port number."),
) -> None:
    store = AppStore(
        data_root=data_root,
        annotation_root=annotation_root,
        export_root=export_root,
        annotator_id=annotator_id,
    )
    demo = _build_gradio_app(store)
    demo.launch(server_name=host, server_port=port)


if __name__ == "__main__":
    app()
