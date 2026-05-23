from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

import sys

PROJ_ROOT = Path(__file__).resolve().parents[1]
if str(PROJ_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJ_ROOT))

from rafe.annotation_utils import load_all_audit_files
from rafe.project_paths import EXTRACT_DIR


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Inspect a TASK13 Extract snapshot.")
    parser.add_argument("--extract-root", default=str(EXTRACT_DIR))
    return parser


def main() -> None:
    args = build_parser().parse_args()
    extract_root = Path(args.extract_root)
    task13_files = sorted(extract_root.rglob("*_TASK13_AUDIT.json"))
    task12_files = sorted(extract_root.rglob("*_TASK12_EXTRACTIONS.json"))
    factor_files = sorted(extract_root.rglob("*_FACTORS_DETAILED.json"))
    rows = load_all_audit_files(extract_root)

    tickers = sorted({row["ticker"] for row in rows})
    filing_keys = {(row["ticker"], row["report_date"], row["filing"]) for row in rows}
    by_year = Counter(row["report_date"][:4] for row in rows if row.get("report_date"))
    by_label = Counter(row["model_label"] for row in rows if row.get("model_label"))

    print(f"extract_root={extract_root}")
    print(f"task13_files={len(task13_files)}")
    print(f"task12_files={len(task12_files)}")
    print(f"factor_detail_files={len(factor_files)}")
    print(f"factor_records={len(rows)}")
    print(f"tickers={len(tickers)}")
    print(f"filings_with_factor_rows={len(filing_keys)}")
    print("year_counts=" + ",".join(f"{year}:{count}" for year, count in sorted(by_year.items())))
    print("label_counts=" + ",".join(f"{label}:{count}" for label, count in sorted(by_label.items())))


if __name__ == "__main__":
    main()

