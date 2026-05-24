from __future__ import annotations

import importlib.util
import json
import logging
import os
import re
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Iterable

import requests
from openai import OpenAI


RAW_RE = re.compile(
    r"^(?P<ticker>[A-Z0-9._-]+)_(?P<form>10-K|10-Q)_(?P<date>\d{4}-\d{2}-\d{2})\.md$",
    re.IGNORECASE,
)
TASK12_RE = re.compile(
    r"^(?P<ticker>[A-Z0-9._-]+)_(?P<date>\d{2}-\d{2}-\d{4})_(?P<form>10-K|10-Q)_TASK12_EXTRACTIONS\.json$",
    re.IGNORECASE,
)


def parse_raw(path: Path):
    match = RAW_RE.match(path.name)
    if not match:
        return None
    date_iso = match.group("date")
    return match.group("ticker").upper(), match.group("form").upper(), date_iso, int(date_iso[:4])


def parse_task12(path: Path):
    match = TASK12_RE.match(path.name)
    if not match:
        return None
    date_iso = datetime.strptime(match.group("date"), "%m-%d-%Y").strftime("%Y-%m-%d")
    return match.group("ticker").upper(), match.group("form").upper(), date_iso, int(date_iso[:4])


def iso_to_mdy(date_iso: str) -> str:
    return datetime.strptime(date_iso, "%Y-%m-%d").strftime("%m-%d-%Y")


def backend_auto() -> str:
    if importlib.util.find_spec("sglang") is not None:
        return "sglang"
    if importlib.util.find_spec("vllm") is not None:
        return "vllm"
    raise RuntimeError("Neither sglang nor vllm is installed.")


def launch_server(
    backend: str,
    model: str,
    lora_adapter: str | None,
    port: int,
    max_len: int,
    served_name: str,
) -> subprocess.Popen:
    env = os.environ.copy()
    env.setdefault("CUDA_VISIBLE_DEVICES", "0")

    if backend == "sglang":
        cmd = [
            sys.executable,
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
        ]
        if lora_adapter:
            cmd.extend(["--lora-paths", f"{served_name}={lora_adapter}"])
    else:
        cmd = [
            sys.executable,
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
        ]
        if lora_adapter:
            cmd.extend(["--enable-lora", "--lora-modules", f"{served_name}={lora_adapter}"])

    logging.info("Launching %s server: %s", backend, " ".join(cmd))
    return subprocess.Popen(cmd, env=env)


def wait_server(port: int, timeout_s: int = 180) -> bool:
    start = time.time()
    url = f"http://127.0.0.1:{port}/v1/models"
    while time.time() - start < timeout_s:
        try:
            resp = requests.get(url, timeout=3)
            if resp.status_code == 200:
                return True
        except Exception:
            pass
        time.sleep(2)
    return False


def build_client(base_url: str) -> OpenAI:
    normalized = base_url.rstrip("/")
    if not normalized.endswith("/v1"):
        normalized = normalized + "/v1"
    return OpenAI(api_key="EMPTY", base_url=normalized)


def chat_json(client: OpenAI, model_name: str, user_prompt: str, max_tokens: int) -> str:
    try:
        resp = client.chat.completions.create(
            model=model_name,
            messages=[{"role": "user", "content": user_prompt}],
            temperature=0,
            response_format={"type": "json_object"},
            max_tokens=max_tokens,
        )
        return resp.choices[0].message.content or ""
    except Exception:
        resp = client.chat.completions.create(
            model=model_name,
            messages=[{"role": "user", "content": user_prompt}],
            temperature=0,
            max_tokens=max_tokens,
        )
        return resp.choices[0].message.content or ""


def parse_or_wrap_json(text: str, fallback: dict) -> dict:
    try:
        return json.loads(text)
    except Exception:
        match = re.search(r"\{.*\}", text, flags=re.DOTALL)
        if match:
            try:
                return json.loads(match.group(0))
            except Exception:
                pass
        return fallback


def miner_prompt(raw_text: str, ticker: str, form: str, report_date: str) -> str:
    return (
        "You are Miner Task 1.2.\n"
        "Extract factor evidence from MD&A and return strict JSON matching TASK12_EXTRACTIONS schema.\n"
        "Include metadata, num_extractions, and extractions.\n\n"
        f"ticker={ticker}\nform={form}\nreport_date={report_date}\n\n"
        "MD&A:\n"
        f"{raw_text}"
    )


def auditor_prompt(task12_obj: dict, ticker: str, form: str, report_date: str) -> str:
    return (
        "You are Auditor Task 1.3.\n"
        "Given TASK12 extraction JSON, return strict TASK13_AUDIT JSON.\n"
        "Each factor audit should include audit_result.reasoning_chain, sentiment_label, confidence_score.\n\n"
        f"ticker={ticker}\nform={form}\nreport_date={report_date}\n\n"
        "TASK12 JSON:\n"
        f"{json.dumps(task12_obj, ensure_ascii=False)}"
    )


def normalize_ticker_set(value: str | None) -> set[str] | None:
    if not value:
        return None
    tickers = {part.strip().upper() for part in value.split(",") if part.strip()}
    return tickers or None


def normalize_form_set(value: str | None) -> set[str] | None:
    if not value:
        return None
    forms = {part.strip().upper() for part in value.split(",") if part.strip()}
    return forms or None


def within_date_range(date_iso: str, start_date: str | None, end_date: str | None) -> bool:
    if start_date and date_iso < start_date:
        return False
    if end_date and date_iso > end_date:
        return False
    return True


def filter_paths(
    paths: Iterable[Path],
    parser,
    tickers: set[str] | None = None,
    forms: set[str] | None = None,
    start_date: str | None = None,
    end_date: str | None = None,
) -> list[Path]:
    selected: list[Path] = []
    for path in paths:
        parsed = parser(path)
        if not parsed:
            continue
        ticker, form, date_iso, _ = parsed
        if tickers and ticker not in tickers:
            continue
        if forms and form not in forms:
            continue
        if not within_date_range(date_iso, start_date, end_date):
            continue
        selected.append(path)
    return sorted(selected)
