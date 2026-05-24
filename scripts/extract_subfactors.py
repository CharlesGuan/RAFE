from __future__ import annotations

import argparse
import json
import logging
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

PROJ_ROOT = Path(__file__).resolve().parents[1]
if str(PROJ_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJ_ROOT))

from rafe.project_paths import MDA_RAW_DIR, MINER_ADAPTER_DIR, PIPELINE_OUTPUT_DIR
from rafe.served_inference import (
    backend_auto,
    build_client,
    chat_json,
    filter_paths,
    iso_to_mdy,
    launch_server,
    miner_prompt,
    normalize_form_set,
    normalize_ticker_set,
    parse_or_wrap_json,
    parse_raw,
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
    parser = argparse.ArgumentParser(description="Run the RAFE miner over markdown filings and write TASK12 outputs.")
    parser.add_argument("--raw-root", default=str(MDA_RAW_DIR))
    parser.add_argument("--out-root", default=str(PIPELINE_OUTPUT_DIR / "stage1_task12"))
    parser.add_argument("--base-model", default=DEFAULT_BASE_MODEL)
    parser.add_argument("--miner-adapter", default=str(MINER_ADAPTER_DIR))
    parser.add_argument("--model-name", default="miner")
    parser.add_argument("--backend", choices=["auto", "sglang", "vllm"], default="auto")
    parser.add_argument("--base-url", default=None, help="Existing OpenAI-compatible base URL, for example http://127.0.0.1:31000")
    parser.add_argument("--port", type=int, default=31000)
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

    raw_root = Path(args.raw_root)
    out_root = Path(args.out_root)
    out_root.mkdir(parents=True, exist_ok=True)

    raw_files = filter_paths(
        raw_root.rglob("*.md"),
        parser=parse_raw,
        tickers=normalize_ticker_set(args.tickers),
        forms=normalize_form_set(args.forms),
        start_date=args.start_date,
        end_date=args.end_date,
    )
    logging.info("Raw markdown files selected: %d", len(raw_files))

    proc = None
    if args.base_url:
        client = build_client(args.base_url)
    else:
        backend = backend_auto() if args.backend == "auto" else args.backend
        proc = launch_server(backend, args.base_model, args.miner_adapter, args.port, 16384, args.model_name)
        if not wait_server(args.port):
            raise RuntimeError("Miner server failed to become ready.")
        client = build_client(f"http://127.0.0.1:{args.port}")

    try:
        def do_stage1(path: Path):
            ticker, form, date_iso, _ = parse_raw(path)
            out_name = f"{ticker}_{iso_to_mdy(date_iso)}_{form}_TASK12_EXTRACTIONS.json"
            out_path = out_root / ticker / out_name
            out_path.parent.mkdir(parents=True, exist_ok=True)
            if out_path.exists() and not args.overwrite:
                return str(out_path)
            raw_text = path.read_text(encoding="utf-8", errors="ignore")
            text = chat_json(client, args.model_name, miner_prompt(raw_text, ticker, form, date_iso), max_tokens=args.max_tokens)
            obj = parse_or_wrap_json(
                text,
                {
                    "schema_version": "task12-v1",
                    "task": "1.2",
                    "metadata": {"ticker": ticker, "filing": form, "year": int(date_iso[:4]), "report_date": date_iso},
                    "num_extractions": 0,
                    "extractions": [],
                },
            )
            out_path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")
            return str(out_path)

        results = run_batch_jobs(raw_files, do_stage1, args.workers)
        ok = sum(1 for value in results.values() if not isinstance(value, Exception))
        logging.info("Finished: ok=%d fail=%d", ok, len(results) - ok)
    finally:
        if proc is not None:
            proc.terminate()


if __name__ == "__main__":
    main()
