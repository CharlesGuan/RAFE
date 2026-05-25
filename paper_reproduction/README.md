# RAFE Paper — Table Reproduction Package

This folder contains scripts to reproduce **every numerical table** in the
RAFE paper from the underlying data (SEC filing evidence, model inference
outputs, and price panel). One folder per table (or table pair).

## Quick start

1. **Set up data** — see [`DATA.md`](DATA.md) for the expected layout of
   `paper_reproduction/data/`, including `Extract/` (TASK12/TASK13 JSON tree),
   `dpo_train.jsonl` (for Table 1), `*_inf*.csv` model inference outputs,
   `daily_prices_2015_2026.csv`, and the Fama-French factor files
   (auto-downloaded by FF5 scripts).
2. **Install dependencies**:
   ```bash
   pip install pandas numpy scipy statsmodels matplotlib pysentiment2 pandas_datareader
   ```
3. **Run any table script**:
   ```bash
   cd paper_reproduction
   python3 tableXX/tableXX_*.py
   ```

If your data already lives outside `paper_reproduction/data/`, set
`RAFE_DATA_DIR` to that directory before running scripts. Table 1 also accepts
`RAFE_DPO_TRAIN` to point directly at `dpo_train.jsonl`.

Output CSVs land in `tableXX/output/`.

## Table → script map

See [`REPRODUCE.md`](REPRODUCE.md) for the complete mapping of paper tables
to scripts and inputs.

## Self-contained tables

Some scripts have no data dependencies and reproduce paper values directly:

- **`table14/table14_ic_comparison.py`** — Embeds canonical L/S IR values
  from Tables 9, 10, 12, 13; computes the IC effect summary.
  Run with no setup: `python3 table14/table14_ic_comparison.py`.

## Verification status (2026-05-24)

| Tables | Status |
|--------|--------|
| 1, 2, 3, 4, 7, 9, 10, 12, 13, 15, 16, 17, 18, 19 | ✅ Reproduce paper values to 2 decimal places |
| 5, 6 | ⚠️ Methodology implemented per paper §B.2; not yet end-to-end tested in this snapshot |
| 14 | ✅ Self-contained, exact match |
| 8, 11 | N/A (LaTeX-only design diagrams) |

## Author identification

This folder is part of an anonymous review package. Scripts contain no
author names, affiliations, or emails. Only `Verified: YYYY-MM-DD` date
stamps appear in docstrings.
