import argparse
import importlib.util
import json
import logging
import os
import re
import sys
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path

import requests
from openai import OpenAI

PROJ_ROOT = Path(__file__).resolve().parents[1]
if str(PROJ_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJ_ROOT))

from rafe.project_paths import AUDITOR_ADAPTER_DIR, MDA_RAW_DIR, MINER_ADAPTER_DIR, PIPELINE_OUTPUT_DIR


RAW_RE = re.compile(r"^(?P<ticker>[A-Z0-9._-]+)_(?P<form>10-K|10-Q)_(?P<date>\d{4}-\d{2}-\d{2})\.md$", re.IGNORECASE)
TEST_YEARS = {2024, 2025, 2026}


def parse_raw(path: Path):
    m = RAW_RE.match(path.name)
    if not m:
        return None
    date_iso = m.group("date")
    year = int(date_iso[:4])
    return m.group("ticker").upper(), m.group("form").upper(), date_iso, year


def iso_to_mdy(date_iso: str):
    return datetime.strptime(date_iso, "%Y-%m-%d").strftime("%m-%d-%Y")


def backend_auto():
    if importlib.util.find_spec("sglang") is not None:
        return "sglang"
    if importlib.util.find_spec("vllm") is not None:
        return "vllm"
    raise RuntimeError("Neither sglang nor vllm is installed.")


def launch_server(backend: str, model: str, lora_adapter: str, port: int, max_len: int, served_name: str):
    env = os.environ.copy()
    env.setdefault("CUDA_VISIBLE_DEVICES", "0")

    if backend == "sglang":
        cmd = [
            "python",
            "-m",
            "sglang.launch_server",
            "--model-path",
            model,
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            "--dtype",
            "bfloat16",
            "--context-length",
            str(max_len),
            "--served-model-name",
            served_name,
            "--lora-paths",
            f"{served_name}={lora_adapter}",
        ]
    else:
        cmd = [
            "python",
            "-m",
            "vllm.entrypoints.openai.api_server",
            "--model",
            model,
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            "--served-model-name",
            served_name,
            "--dtype",
            "bfloat16",
            "--max-model-len",
            str(max_len),
            "--enable-lora",
            "--lora-modules",
            f"{served_name}={lora_adapter}",
        ]

    logging.info("Launching %s server: %s", backend, " ".join(cmd))
    proc = subprocess.Popen(cmd, env=env)
    return proc


def wait_server(port: int, timeout_s: int = 180):
    t0 = time.time()
    url = f"http://127.0.0.1:{port}/v1/models"
    while time.time() - t0 < timeout_s:
        try:
            r = requests.get(url, timeout=3)
            if r.status_code == 200:
                return True
        except Exception:
            pass
        time.sleep(2)
    return False


def chat_json(client: OpenAI, model_name: str, user_prompt: str, max_tokens: int):
    try:
        resp = client.chat.completions.create(
            model=model_name,
            messages=[{"role": "user", "content": user_prompt}],
            temperature=0,
            response_format={"type": "json_object"},
            max_tokens=max_tokens,
        )
        return resp.choices[0].message.content
    except Exception:
        # Some backends may not support response_format; retry plain.
        resp = client.chat.completions.create(
            model=model_name,
            messages=[{"role": "user", "content": user_prompt}],
            temperature=0,
            max_tokens=max_tokens,
        )
        return resp.choices[0].message.content


def miner_prompt(raw_text: str, ticker: str, form: str, report_date: str):
    return (
        "You are Miner Task 1.2.\n"
        "Extract factor evidence from MD&A and return strict JSON matching TASK12_EXTRACTIONS schema.\n"
        "Include metadata, num_extractions, and extractions.\n\n"
        f"ticker={ticker}\nform={form}\nreport_date={report_date}\n\n"
        "MD&A:\n"
        f"{raw_text}"
    )


def auditor_prompt(task12_obj: dict, ticker: str, form: str, report_date: str):
    return (
        "You are Auditor Task 1.3.\n"
        "Given TASK12 extraction JSON, return strict TASK13_AUDIT JSON.\n"
        "Each factor audit should include audit_result.reasoning_chain, sentiment_label, confidence_score.\n\n"
        f"ticker={ticker}\nform={form}\nreport_date={report_date}\n\n"
        "TASK12 JSON:\n"
        f"{json.dumps(task12_obj, ensure_ascii=False)}"
    )


def parse_or_wrap_json(text: str, fallback: dict):
    try:
        return json.loads(text)
    except Exception:
        m = re.search(r"\{.*\}", text, flags=re.DOTALL)
        if m:
            try:
                return json.loads(m.group(0))
            except Exception:
                pass
        return fallback


def run_batch_jobs(items, fn, max_workers: int):
    results = {}
    with ThreadPoolExecutor(max_workers=max_workers) as ex:
        future_map = {ex.submit(fn, item): item for item in items}
        for fut in as_completed(future_map):
            item = future_map[fut]
            try:
                results[item] = fut.result()
            except Exception as e:
                results[item] = e
    return results


def main():
    ap = argparse.ArgumentParser(description="Cascaded Stage1/Stage2 batch inference using SGLang (fallback vLLM).")
    ap.add_argument("--raw_root", default=str(MDA_RAW_DIR))
    ap.add_argument("--base_model", default="Qwen/Qwen3-4B-Instruct")
    ap.add_argument("--miner_adapter", default=str(MINER_ADAPTER_DIR))
    ap.add_argument("--auditor_adapter", default=str(AUDITOR_ADAPTER_DIR))
    ap.add_argument("--out_root", default=str(PIPELINE_OUTPUT_DIR))
    ap.add_argument("--backend", choices=["auto", "sglang", "vllm"], default="auto")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--miner_port", type=int, default=31000)
    ap.add_argument("--auditor_port", type=int, default=31001)
    args = ap.parse_args()

    logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s")

    backend = backend_auto() if args.backend == "auto" else args.backend
    raw_files = []
    for p in Path(args.raw_root).rglob("*.md"):
        parsed = parse_raw(p)
        if not parsed:
            continue
        _, _, _, year = parsed
        if year in TEST_YEARS:
            raw_files.append(p)
    raw_files = sorted(raw_files)
    logging.info("Test-set raw files found: %d", len(raw_files))

    out_root = Path(args.out_root)
    stage1_root = out_root / "stage1_task12"
    stage2_root = out_root / "stage2_task13"
    stage1_root.mkdir(parents=True, exist_ok=True)
    stage2_root.mkdir(parents=True, exist_ok=True)

    miner_proc = launch_server(backend, args.base_model, args.miner_adapter, args.miner_port, 16384, "miner")
    try:
        if not wait_server(args.miner_port):
            raise RuntimeError("Miner server failed to become ready.")
        miner_client = OpenAI(api_key="EMPTY", base_url=f"http://127.0.0.1:{args.miner_port}/v1")

        def do_stage1(path: Path):
            ticker, form, date_iso, _ = parse_raw(path)
            mdy = iso_to_mdy(date_iso)
            out_name = f"{ticker}_{mdy}_{form}_TASK12_EXTRACTIONS.json"
            out_path = stage1_root / ticker / out_name
            out_path.parent.mkdir(parents=True, exist_ok=True)
            raw_text = path.read_text(encoding="utf-8", errors="ignore")
            text = chat_json(miner_client, "miner", miner_prompt(raw_text, ticker, form, date_iso), max_tokens=4096)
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
        ok = sum(1 for v in results.values() if not isinstance(v, Exception))
        logging.info("Stage1 done: ok=%d fail=%d", ok, len(results) - ok)
    finally:
        miner_proc.terminate()

    stage1_files = sorted(stage1_root.rglob("*_TASK12_EXTRACTIONS.json"))

    auditor_proc = launch_server(backend, args.base_model, args.auditor_adapter, args.auditor_port, 4096, "auditor")
    try:
        if not wait_server(args.auditor_port):
            raise RuntimeError("Auditor server failed to become ready.")
        auditor_client = OpenAI(api_key="EMPTY", base_url=f"http://127.0.0.1:{args.auditor_port}/v1")

        def do_stage2(path: Path):
            name = path.name
            m = re.match(r"^(?P<ticker>[A-Z0-9._-]+)_(?P<date>\d{2}-\d{2}-\d{4})_(?P<form>10-K|10-Q)_TASK12_EXTRACTIONS\.json$", name, re.IGNORECASE)
            if not m:
                return None
            ticker = m.group("ticker").upper()
            form = m.group("form").upper()
            date_iso = datetime.strptime(m.group("date"), "%m-%d-%Y").strftime("%Y-%m-%d")
            out_name = f"{ticker}_{m.group('date')}_{form}_TASK13_AUDIT.json"
            out_path = stage2_root / ticker / out_name
            out_path.parent.mkdir(parents=True, exist_ok=True)
            t12_obj = json.loads(path.read_text(encoding="utf-8", errors="ignore"))
            text = chat_json(auditor_client, "auditor", auditor_prompt(t12_obj, ticker, form, date_iso), max_tokens=4096)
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

        results = run_batch_jobs(stage1_files, do_stage2, args.workers)
        ok = sum(1 for v in results.values() if not isinstance(v, Exception))
        logging.info("Stage2 done: ok=%d fail=%d", ok, len(results) - ok)
    finally:
        auditor_proc.terminate()

    logging.info("Cascaded inference finished. Output root: %s", out_root)


if __name__ == "__main__":
    main()
