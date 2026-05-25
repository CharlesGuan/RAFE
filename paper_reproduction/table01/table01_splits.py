"""
Table 1 (tab:splits) — Dataset split counts.

Verifies the four event counts against source data:

  Train      2015–May 2021      7,232   → dpo_train.jsonl (exact line count)
  Val core   May–May 2023       2,280   → TASK13 audits through 2023-05-30
  Val ext    Jun–Dec 2023         617   → TASK13 audits 2023-05-31 to 2023-12-31
  Val total  May 2021–Dec 2023  2,897   → sum of above
  Test       Jan 2024–Jun 2025  1,458   → inference CSVs (exact row count)

Notes
-----
- Training set draws from 54 tickers (the 49 experiment tickers plus FICO,
  IBM, INTC, NTAP, ORCL which had TASK13-labeled data in the training window).
  Those 5 are excluded from *evaluation* only because they have no labeled
  data in the 2024-2025 test window.
- Val core / val ext boundary is 2023-05-30 / 2023-05-31 (not a clean
  calendar month-end): the 3 filings dated 2023-05-31 fall into val ext.
- Test count (1,458) is the number of rows in each inference CSV; the TASK13
  audit contains 55 additional ACN records not included in the inference run.

Verified: 2026-05-18
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import pandas as pd

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
_HERE = Path(__file__).resolve().parent
_REPRODUCE_ROOT = _HERE.parent
_LEGACY_DATA_DIR = _REPRODUCE_ROOT.parent / "data"
_PACKAGE_DATA_DIR = _REPRODUCE_ROOT / "data"
_ENV_DATA_DIR = os.getenv("RAFE_DATA_DIR")
DATA_DIR = Path(_ENV_DATA_DIR) if _ENV_DATA_DIR else (
    _PACKAGE_DATA_DIR if _PACKAGE_DATA_DIR.exists() else _LEGACY_DATA_DIR
)

EXTRACT_DIR = DATA_DIR / "Extract"
DPO_TRAIN_CANDIDATES = [
    Path(os.getenv("RAFE_DPO_TRAIN")) if os.getenv("RAFE_DPO_TRAIN") else None,
    DATA_DIR / "dpo_train.jsonl",
    _LEGACY_DATA_DIR / "dpo_train.jsonl",
    _REPRODUCE_ROOT.parent / "rl-sentiment-shivam" / "reports" / "benchmarks" / "qwen7b_unsloth_dpo" / "dpo_train.jsonl",
]
SFT_INF_CSV = DATA_DIR / "sft_inf.csv"

OUTPUT_DIR = _HERE / "output"
OUTPUT_DIR.mkdir(exist_ok=True)

# Paper values for comparison
PAPER = {
    "train":    7_232,
    "val_core": 2_280,
    "val_ext":    617,
    "val_total": 2_897,
    "test":     1_458,
}

# Boundaries (inclusive)
TRAIN_END    = pd.Timestamp("2021-05-10")   # last date in dpo_train.jsonl
VAL_START    = pd.Timestamp("2021-05-11")
VAL_CORE_END = pd.Timestamp("2023-05-30")   # 3 filings on 2023-05-31 fall in ext
VAL_EXT_END  = pd.Timestamp("2023-12-31")
TEST_START   = pd.Timestamp("2024-01-01")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def count_train(dpo_train_path: Path) -> int:
    """Count lines in dpo_train.jsonl — each line is one training example."""
    if not dpo_train_path.exists():
        raise FileNotFoundError(f"DPO training file not found: {dpo_train_path}")
    with open(dpo_train_path, encoding="utf-8") as f:
        return sum(1 for _ in f)


def resolve_dpo_train_path() -> Path:
    """Prefer the package-local training manifest, then the historical sibling repo."""
    for candidate in DPO_TRAIN_CANDIDATES:
        if candidate is None:
            continue
        if candidate.exists():
            return candidate
    joined = "\n".join(f"  - {path}" for path in DPO_TRAIN_CANDIDATES)
    raise FileNotFoundError(
        "DPO training file not found. Checked:\n"
        f"{joined}"
    )


def load_task13_records(extract_dir: Path) -> pd.DataFrame:
    """Load all TASK13 audit records with a valid sentiment label.

    Returns a DataFrame with columns: date (Timestamp), ticker (str), factor (str).
    """
    rows = []
    for tdir in sorted(extract_dir.iterdir()):
        if not tdir.is_dir():
            continue
        for jf in tdir.glob("*_TASK13_AUDIT.json"):
            parts = jf.name.split("_")
            try:
                m, d, y = parts[1].split("-")
                filing_date = pd.Timestamp(f"{y}-{m}-{d}")
            except Exception:
                continue
            try:
                data = json.loads(jf.read_text(encoding="utf-8"))
            except Exception:
                continue
            for fa in data.get("factor_audits", []):
                lbl = (fa.get("audit_result") or {}).get("sentiment_label", "")
                if lbl:
                    rows.append({
                        "date":   filing_date,
                        "ticker": tdir.name,
                        "factor": fa.get("factor", ""),
                    })
    return pd.DataFrame(rows) if rows else pd.DataFrame(columns=["date", "ticker", "factor"])


def count_test(sft_inf_path: Path) -> int:
    """Row count of the SFT inference CSV — all inference CSVs are identical in size."""
    if not sft_inf_path.exists():
        raise FileNotFoundError(f"Inference CSV not found: {sft_inf_path}")
    return len(pd.read_csv(sft_inf_path))


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    dpo_train_path = resolve_dpo_train_path()
    print(f"Reading training data from: {dpo_train_path}")
    n_train = count_train(dpo_train_path)

    print(f"Reading TASK13 audits from: {EXTRACT_DIR}")
    df = load_task13_records(EXTRACT_DIR)

    val_core = df[(df["date"] >= VAL_START)    & (df["date"] <= VAL_CORE_END)]
    val_ext  = df[(df["date"] > VAL_CORE_END)  & (df["date"] <= VAL_EXT_END)]
    val_all  = df[(df["date"] >= VAL_START)    & (df["date"] <= VAL_EXT_END)]

    print(f"Reading test inference CSV from: {SFT_INF_CSV}")
    n_test = count_test(SFT_INF_CSV)

    results = {
        "train":    n_train,
        "val_core": len(val_core),
        "val_ext":  len(val_ext),
        "val_total": len(val_all),
        "test":     n_test,
    }

    # -----------------------------------------------------------------------
    # Report
    # -----------------------------------------------------------------------
    print()
    print("=" * 70)
    print("Table 1: Dataset Split Counts")
    print("=" * 70)
    fmt = "{:<12s}  {:>10s}  {:>10s}  {}"
    print(fmt.format("Split", "Computed", "Paper", "Match"))
    print("-" * 70)
    for key, computed in results.items():
        paper_val = PAPER[key]
        match = "OK" if computed == paper_val else f"DIFF (diff {computed - paper_val:+d})"
        print(fmt.format(key, f"{computed:,}", f"{paper_val:,}", match))
    print("=" * 70)

    # Ticker coverage in each split
    train_tickers = set()
    with open(dpo_train_path, encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            train_tickers.add(row["row_id"].split("_")[0])

    print(f"\nTrain tickers: {len(train_tickers)}")
    print(f"Val core tickers: {val_core['ticker'].nunique()}")
    print(f"Val ext  tickers: {val_ext['ticker'].nunique()}")

    # Save outputs
    rows_out = []
    labels = {
        "train":     ("Train",      "2015–May 2021",      "SFT; DPO"),
        "val_core":  ("Val (core)", "May 2021–May 2023",  "Hyperparameter tuning"),
        "val_ext":   ("Val (ext)",  "Jun–Dec 2023",       "GPT baseline only"),
        "val_total": ("Val (total)","May 2021–Dec 2023",  "Tuning + GPT baseline"),
        "test":      ("Test",       "Jan 2024–Jun 2025",  "Backtest"),
    }
    for key, computed in results.items():
        split_name, period, role = labels[key]
        rows_out.append({
            "Split":    split_name,
            "Period":   period,
            "Computed": computed,
            "Paper":    PAPER[key],
            "Match":    computed == PAPER[key],
            "Role":     role,
        })

    out_path = OUTPUT_DIR / "table01_splits.csv"
    pd.DataFrame(rows_out).to_csv(out_path, index=False)
    print(f"\nSaved: {out_path}")


if __name__ == "__main__":
    main()
