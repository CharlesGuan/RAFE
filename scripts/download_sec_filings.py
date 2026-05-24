from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

PROJ_ROOT = Path(__file__).resolve().parents[1]
if str(PROJ_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJ_ROOT))

from rafe.project_paths import DATA_DIR, MDA_RAW_DIR
from rafe.sec_filings import download_filings


DEFAULT_RAW_HTML_DIR = DATA_DIR / "sec_filings_html"
DEFAULT_TEXT_ROOT = MDA_RAW_DIR
DEFAULT_MANIFEST = DATA_DIR / "sec_filings_manifest.csv"


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Download SEC filings and save section text for RAFE.")
    parser.add_argument("--tickers", required=True, help="Comma-separated ticker list, for example AAPL,MSFT,NVDA")
    parser.add_argument("--forms", default="10-K", help="Comma-separated SEC forms, for example 10-K or 10-K,10-Q")
    parser.add_argument("--start-date", default=None, help="Inclusive start date in YYYY-MM-DD format")
    parser.add_argument("--end-date", default=None, help="Inclusive end date in YYYY-MM-DD format")
    parser.add_argument("--raw-html-root", default=str(DEFAULT_RAW_HTML_DIR))
    parser.add_argument("--text-root", default=str(DEFAULT_TEXT_ROOT))
    parser.add_argument("--manifest-path", default=str(DEFAULT_MANIFEST))
    parser.add_argument("--section-scope", choices=["mda", "filing"], default="mda")
    parser.add_argument("--user-agent", default=None, help="SEC user agent string; can also come from SEC_USER_AGENT")
    parser.add_argument("--overwrite", action="store_true")
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s")

    tickers = [part.strip().upper() for part in args.tickers.split(",") if part.strip()]
    forms = {part.strip().upper() for part in args.forms.split(",") if part.strip()}

    rows = download_filings(
        tickers=tickers,
        forms=forms,
        start_date=args.start_date,
        end_date=args.end_date,
        raw_root=Path(args.raw_html_root),
        text_root=Path(args.text_root),
        manifest_path=Path(args.manifest_path),
        overwrite=args.overwrite,
        user_agent=args.user_agent,
        section_scope=args.section_scope,
    )
    downloaded = sum(1 for row in rows if row["status"] == "downloaded")
    skipped = sum(1 for row in rows if row["status"] == "skipped_existing")
    failed = len(rows) - downloaded - skipped
    logging.info("Finished: downloaded=%d skipped=%d failed=%d", downloaded, skipped, failed)


if __name__ == "__main__":
    main()
