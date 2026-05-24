from __future__ import annotations

import csv
import html
import json
import logging
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import requests


SEC_TICKERS_URL = "https://www.sec.gov/files/company_tickers.json"
SEC_SUBMISSIONS_URL = "https://data.sec.gov/submissions/CIK{cik}.json"
SEC_ARCHIVES_URL = "https://www.sec.gov/Archives/edgar/data/{cik_numeric}/{accession_nodash}/{document}"

TAG_RE = re.compile(r"<[^>]+>")
SCRIPT_STYLE_RE = re.compile(r"(?is)<(script|style)[^>]*>.*?</\1>")
COMMENT_RE = re.compile(r"(?is)<!--.*?-->")
LINEBREAK_TAG_RE = re.compile(r"(?is)</?(div|p|br|tr|li|table|section|article|h1|h2|h3|h4|h5|h6)[^>]*>")
SPACE_RE = re.compile(r"[ \t]+")
MULTI_NEWLINE_RE = re.compile(r"\n{3,}")

ITEM7_RE = re.compile(
    r"\bITEM\s+7\.?\s+MANAGEMENT['’]S\s+DISCUSSION\s+AND\s+ANALYSIS(?:\s+OF\s+FINANCIAL\s+CONDITION\s+AND\s+RESULTS\s+OF\s+OPERATIONS)?\b",
    re.IGNORECASE,
)
ITEM7A_RE = re.compile(r"\bITEM\s+7A\.?\s+QUANTITATIVE\s+AND\s+QUALITATIVE\s+DISCLOSURES\b", re.IGNORECASE)
ITEM8_RE = re.compile(r"\bITEM\s+8\.?\s+FINANCIAL\s+STATEMENTS\b", re.IGNORECASE)
Q_ITEM2_RE = re.compile(
    r"\bPART\s+I\s+ITEM\s+2\.?\s+MANAGEMENT['’]S\s+DISCUSSION\s+AND\s+ANALYSIS(?:\s+OF\s+FINANCIAL\s+CONDITION\s+AND\s+RESULTS\s+OF\s+OPERATIONS)?\b",
    re.IGNORECASE,
)
Q_ITEM3_RE = re.compile(r"\bPART\s+I\s+ITEM\s+3\.?\s+QUANTITATIVE\s+AND\s+QUALITATIVE\s+DISCLOSURES\b", re.IGNORECASE)
Q_ITEM1A_RE = re.compile(r"\bPART\s+II\s+ITEM\s+1A\.?\s+RISK\s+FACTORS\b", re.IGNORECASE)


@dataclass
class FilingRecord:
    ticker: str
    cik: str
    form: str
    filing_date: str
    accession_number: str
    primary_document: str

    @property
    def accession_nodash(self) -> str:
        return self.accession_number.replace("-", "")

    @property
    def cik_numeric(self) -> str:
        return str(int(self.cik))

    @property
    def archive_url(self) -> str:
        return SEC_ARCHIVES_URL.format(
            cik_numeric=self.cik_numeric,
            accession_nodash=self.accession_nodash,
            document=self.primary_document,
        )


def build_session(user_agent: str | None = None) -> requests.Session:
    session = requests.Session()
    effective_user_agent = user_agent or os.getenv("SEC_USER_AGENT")
    if not effective_user_agent:
        raise ValueError("SEC_USER_AGENT is required for SEC downloads.")
    session.headers.update(
        {
            "User-Agent": effective_user_agent,
            "Accept-Encoding": "gzip, deflate",
            "Host": "www.sec.gov",
        }
    )
    return session


def fetch_ticker_map(session: requests.Session) -> dict[str, str]:
    resp = session.get(SEC_TICKERS_URL, timeout=30)
    resp.raise_for_status()
    payload = resp.json()
    out: dict[str, str] = {}
    for row in payload.values():
        ticker = str(row.get("ticker", "")).upper().strip()
        cik = str(row.get("cik_str", "")).strip()
        if ticker and cik:
            out[ticker] = cik.zfill(10)
    return out


def fetch_submissions(session: requests.Session, cik: str) -> dict:
    url = SEC_SUBMISSIONS_URL.format(cik=cik)
    resp = session.get(url, timeout=30)
    resp.raise_for_status()
    return resp.json()


def iter_recent_filings(
    submissions: dict,
    ticker: str,
    cik: str,
    forms: set[str],
    start_date: str | None,
    end_date: str | None,
) -> list[FilingRecord]:
    recent = ((submissions.get("filings") or {}).get("recent") or {})
    filings: list[FilingRecord] = []
    form_list = recent.get("form") or []
    date_list = recent.get("filingDate") or []
    accession_list = recent.get("accessionNumber") or []
    document_list = recent.get("primaryDocument") or []

    for form, filing_date, accession, document in zip(form_list, date_list, accession_list, document_list):
        form = str(form).upper().strip()
        filing_date = str(filing_date).strip()
        if form not in forms:
            continue
        if start_date and filing_date < start_date:
            continue
        if end_date and filing_date > end_date:
            continue
        if not accession or not document:
            continue
        filings.append(
            FilingRecord(
                ticker=ticker,
                cik=cik,
                form=form,
                filing_date=filing_date,
                accession_number=str(accession),
                primary_document=str(document),
            )
        )
    return filings


def html_to_text(payload: str) -> str:
    text = COMMENT_RE.sub("\n", payload)
    text = SCRIPT_STYLE_RE.sub("\n", text)
    text = LINEBREAK_TAG_RE.sub("\n", text)
    text = TAG_RE.sub(" ", text)
    text = html.unescape(text)
    text = text.replace("\r", "\n").replace("\xa0", " ")
    lines = [SPACE_RE.sub(" ", line).strip() for line in text.splitlines()]
    text = "\n".join(line for line in lines if line)
    return MULTI_NEWLINE_RE.sub("\n\n", text).strip()


def _slice_between(text: str, start_match: re.Match[str] | None, end_candidates: Iterable[re.Pattern[str]]) -> str:
    if not start_match:
        return text
    start = start_match.start()
    end = len(text)
    for pattern in end_candidates:
        match = pattern.search(text, start_match.end())
        if match:
            end = min(end, match.start())
    return text[start:end].strip()


def extract_relevant_text(text: str, form: str, section_scope: str = "mda") -> tuple[str, str]:
    if section_scope == "filing":
        return text, "full_filing"

    if form == "10-K":
        section = _slice_between(text, ITEM7_RE.search(text), [ITEM7A_RE, ITEM8_RE])
        return (section or text), "item_7_mda" if section else "full_filing_fallback"

    if form == "10-Q":
        section = _slice_between(text, Q_ITEM2_RE.search(text), [Q_ITEM3_RE, Q_ITEM1A_RE])
        return (section or text), "part_i_item_2_mda" if section else "full_filing_fallback"

    return text, "full_filing"


def download_filing_html(session: requests.Session, record: FilingRecord) -> str:
    resp = session.get(record.archive_url, timeout=60)
    resp.raise_for_status()
    return resp.text


def write_manifest(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "ticker",
                "form",
                "filing_date",
                "cik",
                "accession_number",
                "primary_document",
                "archive_url",
                "raw_html_path",
                "text_path",
                "section_scope",
                "section_name",
                "text_chars",
                "status",
            ],
        )
        writer.writeheader()
        writer.writerows(rows)


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def save_filing_artifacts(
    raw_root: Path,
    text_root: Path,
    record: FilingRecord,
    html_payload: str,
    section_scope: str,
    overwrite: bool,
) -> dict:
    raw_dir = raw_root / record.ticker / record.form
    text_dir = text_root / record.ticker
    raw_dir.mkdir(parents=True, exist_ok=True)
    text_dir.mkdir(parents=True, exist_ok=True)

    stem = f"{record.ticker}_{record.form}_{record.filing_date}"
    raw_path = raw_dir / f"{stem}.html"
    text_path = text_dir / f"{stem}.md"

    if not overwrite and raw_path.exists() and text_path.exists():
        text_chars = len(text_path.read_text(encoding="utf-8", errors="ignore"))
        return {
            "ticker": record.ticker,
            "form": record.form,
            "filing_date": record.filing_date,
            "cik": record.cik,
            "accession_number": record.accession_number,
            "primary_document": record.primary_document,
            "archive_url": record.archive_url,
            "raw_html_path": str(raw_path),
            "text_path": str(text_path),
            "section_scope": section_scope,
            "section_name": "existing",
            "text_chars": text_chars,
            "status": "skipped_existing",
        }

    text = html_to_text(html_payload)
    extracted_text, section_name = extract_relevant_text(text, record.form, section_scope=section_scope)
    raw_path.write_text(html_payload, encoding="utf-8")
    text_path.write_text(extracted_text, encoding="utf-8")

    return {
        "ticker": record.ticker,
        "form": record.form,
        "filing_date": record.filing_date,
        "cik": record.cik,
        "accession_number": record.accession_number,
        "primary_document": record.primary_document,
        "archive_url": record.archive_url,
        "raw_html_path": str(raw_path),
        "text_path": str(text_path),
        "section_scope": section_scope,
        "section_name": section_name,
        "text_chars": len(extracted_text),
        "status": "downloaded",
    }


def download_filings(
    tickers: list[str],
    forms: set[str],
    start_date: str | None,
    end_date: str | None,
    raw_root: Path,
    text_root: Path,
    manifest_path: Path,
    overwrite: bool = False,
    user_agent: str | None = None,
    section_scope: str = "mda",
) -> list[dict]:
    session = build_session(user_agent=user_agent)
    ticker_map = fetch_ticker_map(session)
    rows: list[dict] = []

    for ticker in tickers:
        if ticker not in ticker_map:
            logging.warning("Skipping unknown SEC ticker: %s", ticker)
            continue
        cik = ticker_map[ticker]
        submissions = fetch_submissions(session, cik)
        filings = iter_recent_filings(submissions, ticker, cik, forms, start_date, end_date)
        logging.info("%s: %d filing(s) selected", ticker, len(filings))
        for filing in filings:
            try:
                html_payload = download_filing_html(session, filing)
                rows.append(
                    save_filing_artifacts(
                        raw_root=raw_root,
                        text_root=text_root,
                        record=filing,
                        html_payload=html_payload,
                        section_scope=section_scope,
                        overwrite=overwrite,
                    )
                )
            except Exception as exc:
                rows.append(
                    {
                        "ticker": filing.ticker,
                        "form": filing.form,
                        "filing_date": filing.filing_date,
                        "cik": filing.cik,
                        "accession_number": filing.accession_number,
                        "primary_document": filing.primary_document,
                        "archive_url": filing.archive_url,
                        "raw_html_path": "",
                        "text_path": "",
                        "section_scope": section_scope,
                        "section_name": "",
                        "text_chars": 0,
                        "status": f"error: {exc}",
                    }
                )

    write_manifest(manifest_path, rows)
    write_jsonl(manifest_path.with_suffix(".jsonl"), rows)
    return rows
