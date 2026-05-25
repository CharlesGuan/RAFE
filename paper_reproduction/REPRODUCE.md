# RAFE Paper — Table Reproduction Map

This document maps every numerical table in the paper to its reproduction
script. Each script lives in `tableXX/` and writes its CSV to
`tableXX/output/`.

## Quick map

| Paper table | Folder | Script | Inputs from `data/` |
|---|---|---|---|
| **Table 1** Dataset splits | `table01/` | `table01_splits.py` | `Extract/` |
| **Table 2** Label dist (all splits) | `table02/` | `table02_label_dist.py` | `Extract/`, model `*_inf*.csv` |
| **Table 3** Per-factor LS Sharpe (daily) | `table03/` | `table03_factor_ls_daily.py` | `Extract/`, prices, model CSVs |
| **Table 4** Per-factor LS Sharpe (monthly) | `table04/` | `table04_factor_ls_monthly.py` | `Extract/`, prices, model CSVs |
| **Tables 5 & 6** Factor monotonicity (1-day & 21-day) | `table05_06/` | `table05_06_factor_monotonicity.py` | `Extract/`, prices, model CSVs |
| **Table 7** Filing-level label counts | `table07/` | `table07_majority_label_dist.py` | `Extract/`, model CSVs |
| **Table 8** Aggregation design (no-IC) | — | LaTeX diagram in paper | — |
| **Tables 9 & 10** Cohort no-IC (daily/monthly) | `table09_10/` | `table09_majority_cohort_daily.py`, `table10_majority_cohort_monthly.py` | `Extract/`, prices, model CSVs |
| **Table 11** Aggregation design (IC-selected) | — | LaTeX diagram in paper | — |
| **Tables 12 & 13** Cohort IC-selected (daily/monthly) | `table12_13/` | `table12_ic_cohort_daily.py`, `table13_ic_cohort_monthly.py` | `Extract/`, prices, model CSVs, IC weight caches |
| **Table 14** IC effect summary | `table14/` | `table14_ic_comparison.py` | (none — embedded canonical values) |
| **Tables 15 & 16** FF5 factor-level (daily/monthly) | `table15_16/` | `table15_ff5_factor_ls_daily.py`, `table16_ff5_factor_ls_monthly.py` | `Extract/`, prices, model CSVs, FF5 factors |
| **Tables 17 & 18** FF5 IC cohort (daily/monthly) | `table17_18/` | `table17_18_ff5_ic_cohort.py` | `Extract/`, prices, model CSVs, IC caches, FF5 |
| **Table 19** Factor taxonomy | `table19/` | `table19_factor_taxonomy.py` | TASK12 JSONs (all 62 tickers) |

## Setup

1. Place inputs in `paper_reproduction/data/` per [`DATA.md`](DATA.md).
2. Install dependencies:
   ```bash
   pip install pandas numpy scipy statsmodels matplotlib pysentiment2 pandas_datareader
   ```
3. From the `paper_reproduction/` directory, run any script:
   ```bash
   python3 tableXX/tableXX_*.py
   ```

## Self-contained tables (no `data/` needed)

- **Table 14** — `python3 table14/table14_ic_comparison.py` runs immediately
  with no data setup; uses the canonical L/S IR values from the current
  paper Tables 9, 10, 12, 13.

## Verification status

- Tables **1, 2, 3, 4, 7, 9, 10, 12, 13, 15, 16, 17, 18, 19**:
  reproduce paper to 2 decimal places against the canonical `data/Extract/`
  tree (49-ticker experimental pipeline; 62-ticker for taxonomy).
- Tables **5, 6**: methodology implemented per paper §B.2; verify after
  data paths are configured.
- Table **14**: 100% exact match (self-contained).

## Outputs

Each script writes one or more CSVs to `tableXX/output/`. CSV column
layouts mirror the paper's table structure for easy copy/paste into
a LaTeX longtable. Some scripts (e.g., `table14`) also print LaTeX-ready
cells with `\mathbf{}` highlighting.

## Last refreshed

2026-05-24 — refreshed all cohort CSVs after the EXTRACT_DIR canonical-source
change (ACN ticker excluded from experimental pipeline; full 62-ticker set
retained for the taxonomy table).
