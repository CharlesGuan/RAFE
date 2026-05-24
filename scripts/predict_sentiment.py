from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from openai import OpenAI

PROJ_ROOT = Path(__file__).resolve().parents[1]
if str(PROJ_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJ_ROOT))

from rafe.model_registry import (
    build_closed_model_client,
    ensure_open_model_downloaded,
    format_model_presets,
    get_model_preset,
)
from rafe.project_paths import AUDITOR_ADAPTER_DIR, PIPELINE_OUTPUT_DIR
from rafe.served_inference import (
    auditor_prompt,
    backend_auto,
    build_client,
    chat_json,
    filter_paths,
    iso_to_mdy,
    launch_server,
    normalize_form_set,
    normalize_ticker_set,
    parse_or_wrap_json,
    parse_task12,
    wait_server,
)


DEFAULT_BASE_MODEL = "Qwen/Qwen3-4B-Instruct"


def run_batch_jobs(items, fn, max_workers: int):
    results = {}
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        future_map = {executor.submit(fn, item): item for item in items}
        for future in as_completed(future_map):
            item = future_map[future]
            try:
                results[item] = future.result()
            except Exception as exc:
                results[item] = exc
    return results


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run the RAFE auditor over TASK12 outputs and write TASK13 sentiment JSON.")
    parser.add_argument("--task12-root", default=str(PIPELINE_OUTPUT_DIR / "stage1_task12"))
    parser.add_argument("--out-root", default=str(PIPELINE_OUTPUT_DIR / "stage2_task13"))
    parser.add_argument("--model", default=None, help="Named model preset for auditing.")
    parser.add_argument("--list-models", action="store_true", help="List available auditor model presets and exit.")
    parser.add_argument("--download-dir", default=None, help="Local directory for downloaded open-source checkpoints.")
    parser.add_argument("--yes", action="store_true", help="Download open-source checkpoints without prompting.")
    parser.add_argument("--api-key", default=None, help="API key for closed-source models.")
    parser.add_argument("--api-base-url", default=None, help="Optional base URL for closed-source APIs.")
    parser.add_argument("--base-model", default=DEFAULT_BASE_MODEL)
    parser.add_argument("--auditor-adapter", default=str(AUDITOR_ADAPTER_DIR))
    parser.add_argument("--model-name", default="auditor")
    parser.add_argument("--backend", choices=["auto", "sglang", "vllm"], default="auto")
    parser.add_argument("--base-url", default=None, help="Existing OpenAI-compatible base URL, for example http://127.0.0.1:31001")
    parser.add_argument("--port", type=int, default=31001)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--tickers", default=None)
    parser.add_argument("--forms", default="10-K,10-Q")
    parser.add_argument("--start-date", default=None)
    parser.add_argument("--end-date", default=None)
    parser.add_argument("--max-tokens", type=int, default=4096)
    parser.add_argument("--overwrite", action="store_true")
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s")

    if args.list_models:
        print(format_model_presets("auditor"))
        return

    task12_root = Path(args.task12_root)
    out_root = Path(args.out_root)
    out_root.mkdir(parents=True, exist_ok=True)

    task12_files = filter_paths(
        task12_root.rglob("*_TASK12_EXTRACTIONS.json"),
        parser=parse_task12,
        tickers=normalize_ticker_set(args.tickers),
        forms=normalize_form_set(args.forms),
        start_date=args.start_date,
        end_date=args.end_date,
    )
    logging.info("Task12 files selected: %d", len(task12_files))

    proc = None
    request_model_name = args.model_name
    if args.model:
        preset = get_model_preset("auditor", args.model)
        request_model_name = preset.model_id
        if preset.provider == "open-source":
            local_model_path = ensure_open_model_downloaded(
                preset,
                download_root=Path(args.download_dir) if args.download_dir else None,
                assume_yes=args.yes,
            )
            backend = backend_auto() if args.backend == "auto" else args.backend
            proc = launch_server(backend, str(local_model_path), None, args.port, 4096, preset.name)
            if not wait_server(args.port):
                raise RuntimeError("Auditor server failed to become ready.")
            client: OpenAI = build_client(f"http://127.0.0.1:{args.port}")
            request_model_name = preset.name
        else:
            api_key = args.api_key or os.getenv("OPENAI_API_KEY")
            if not api_key:
                raise RuntimeError("Closed-source audit models require --api-key or OPENAI_API_KEY.")
            client = build_closed_model_client(api_key=api_key, base_url=args.api_base_url)
    elif args.base_url:
        client = build_client(args.base_url)
    else:
        backend = backend_auto() if args.backend == "auto" else args.backend
        proc = launch_server(backend, args.base_model, args.auditor_adapter, args.port, 4096, args.model_name)
        if not wait_server(args.port):
            raise RuntimeError("Auditor server failed to become ready.")
        client = build_client(f"http://127.0.0.1:{args.port}")

    try:
        def do_stage2(path: Path):
            ticker, form, date_iso, _ = parse_task12(path)
            out_name = f"{ticker}_{iso_to_mdy(date_iso)}_{form}_TASK13_AUDIT.json"
            out_path = out_root / ticker / out_name
            out_path.parent.mkdir(parents=True, exist_ok=True)
            if out_path.exists() and not args.overwrite:
                return str(out_path)
            task12_obj = json.loads(path.read_text(encoding="utf-8", errors="ignore"))
            text = chat_json(client, request_model_name, auditor_prompt(task12_obj, ticker, form, date_iso), max_tokens=args.max_tokens)
            obj = parse_or_wrap_json(
                text,
                {
                    "schema_version": "task13-v1",
                    "task": "1.3",
                    "metadata": {"ticker": ticker, "filing": form, "year": int(date_iso[:4]), "report_date": date_iso},
                    "num_factors": 0,
                    "factor_audits": [],
                },
            )
            out_path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")
            return str(out_path)

        results = run_batch_jobs(task12_files, do_stage2, args.workers)
        ok = sum(1 for value in results.values() if not isinstance(value, Exception))
        logging.info("Finished: ok=%d fail=%d", ok, len(results) - ok)
    finally:
        if proc is not None:
            proc.terminate()


if __name__ == "__main__":
    main()
