"""
Tables 5 & 6 (tab:factor_mono_1d, tab:factor_mono) — Best monotone model per
parent factor at 1-day and 21-day excess-return horizons.

For each (filing, parent factor) pair:
  - aggregate the model's subfactor labels via majority vote → Neg/Neu/Pos
  - measure excess return vs the equal-weight IT-sector benchmark

A (model, factor) pair PASSES the monotonicity test if:
  mean(Neg cohort) < mean(Neu cohort) < mean(Pos cohort)
  AND each cohort has at least 3 filings.

For each factor we report:
  - the passing model with the largest Pos-Neg spread
  - other passing models ("Also monotone")
  - per-cohort mean excess returns

Two horizons:
  - Table 5: 1-day excess return, 1-day entry delay (t+1 to t+2)
  - Table 6: 21-day excess return from filing date (t to t+21)

Test period: 2024-01-01 to 2025-06-30.

Output: two CSVs (one per horizon), each with rows = 14 parent factors and
columns:
  factor, best_model, neg_pct, neu_pct, pos_pct, pos_minus_neg, also_monotone,
  neg_n, neu_n, pos_n

Verified: 2026-05-24
"""

from __future__ import annotations

import os
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Paths — assumes snapshot layout (parent of this script holds utils.py)
# ---------------------------------------------------------------------------
_HERE = Path(__file__).resolve().parent
_SNAP = _HERE.parent
sys.path.insert(0, str(_SNAP))

from utils import (
    DATA_DIR,
    PARENT_FACTORS,
    MODEL_SPECS,
    coarse,
    majority_vote,
    load_model_data,
    load_price_panel,
)

OUTPUT_DIR = _HERE / "output"
OUTPUT_DIR.mkdir(exist_ok=True)

TEST_START = "2024-01-01"
TEST_END   = "2025-06-30"
MIN_FILINGS_PER_COHORT = 3
HORIZONS = {"1d": 1, "21d": 21}   # Table 5 = 1d (with delay 1), Table 6 = 21d (no delay)
ENTRY_DELAY = {"1d": 1, "21d": 0}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def compute_filing_excess_return(
    df_filings: pd.DataFrame,
    price_wide: pd.DataFrame,
    horizon_days: int,
    entry_delay_days: int,
) -> pd.DataFrame:
    """
    For each (Symbol, FilingDate), compute the cumulative excess return over
    the equal-weight IT-sector benchmark.

    Excess = stock_return(t+delay .. t+delay+horizon)
           - benchmark_return(t+delay .. t+delay+horizon)

    Returns df with columns: Symbol, FilingDate, ExcessReturn.
    """
    cal = price_wide.index
    rets = price_wide.pct_change(fill_method=None)
    bench = rets.mean(axis=1)  # equal-weight IT-sector benchmark

    out = []
    for _, row in df_filings.iterrows():
        sym = row["Symbol"]
        fdate = pd.Timestamp(row["FilingDate"])
        # Find entry index (first trading day >= fdate, then add delay)
        cal_after = cal[cal >= fdate]
        if len(cal_after) <= entry_delay_days:
            continue
        entry_idx = cal.get_loc(cal_after[entry_delay_days])
        exit_idx = entry_idx + horizon_days
        if exit_idx >= len(cal):
            continue
        # Excess return over the horizon
        if sym not in price_wide.columns:
            continue
        stock_window = rets.iloc[entry_idx:exit_idx + 1][sym]
        bench_window = rets.iloc[entry_idx:exit_idx + 1]
        if stock_window.isna().any():
            continue
        stock_cum  = (1 + stock_window).prod() - 1
        bench_cum  = (1 + bench_window.mean(axis=1)).prod() - 1
        out.append({"Symbol": sym, "FilingDate": fdate, "ExcessReturn": stock_cum - bench_cum})
    return pd.DataFrame(out)


def aggregate_filing_factor_labels(model_df: pd.DataFrame) -> pd.DataFrame:
    """
    For each (Symbol, FilingDate, parent_factor) take a majority vote across
    that factor's subfactor labels.  Returns df with columns:
    Symbol, FilingDate, parent_factor, coarse_label.
    """
    if "parent_factor" not in model_df.columns:
        # Map subfactor → parent factor.  PARENT_FACTORS is dict {parent: [subfactors]}.
        sub2par = {sub: par for par, subs in PARENT_FACTORS.items() for sub in subs} \
                  if isinstance(PARENT_FACTORS, dict) else {}
        if sub2par and "subfactor" in model_df.columns:
            model_df = model_df.copy()
            model_df["parent_factor"] = model_df["subfactor"].map(sub2par)
        else:
            raise ValueError("Cannot determine parent_factor — utils.PARENT_FACTORS shape unexpected")

    grp = (
        model_df.dropna(subset=["parent_factor", "label"])
        .groupby(["Symbol", "FilingDate", "parent_factor"])["label"]
        .agg(majority_vote)
        .reset_index()
        .rename(columns={"label": "coarse_label"})
    )
    return grp


def monotone_test(group: pd.DataFrame) -> tuple[bool, dict]:
    """
    group is one (model, factor) slice with columns coarse_label, ExcessReturn.
    Returns (passes, info_dict).
    """
    cohorts = {}
    for c in ("Neg", "Neu", "Pos"):
        sub = group[group["coarse_label"] == c]
        cohorts[c] = sub["ExcessReturn"].mean() if len(sub) >= MIN_FILINGS_PER_COHORT else np.nan
        cohorts[f"{c}_n"] = len(sub)
    passes = (
        all(not np.isnan(cohorts[c]) for c in ("Neg", "Neu", "Pos"))
        and cohorts["Neg"] < cohorts["Neu"] < cohorts["Pos"]
    )
    return passes, cohorts


def best_monotone_per_factor(
    per_filing_label: pd.DataFrame,
    excess: pd.DataFrame,
    model_name: str,
) -> dict:
    """
    Returns {factor: (passes, neg, neu, pos, spread, neg_n, neu_n, pos_n)}.
    """
    joined = per_filing_label.merge(excess, on=["Symbol", "FilingDate"], how="inner")
    out = {}
    for factor in per_filing_label["parent_factor"].unique():
        slice_ = joined[joined["parent_factor"] == factor]
        passes, info = monotone_test(slice_)
        out[factor] = {
            "passes": passes,
            "neg": info["Neg"], "neu": info["Neu"], "pos": info["Pos"],
            "spread": info["Pos"] - info["Neg"] if passes else np.nan,
            "neg_n": info["Neg_n"], "neu_n": info["Neu_n"], "pos_n": info["Pos_n"],
        }
    return out


def build_horizon_table(
    horizon_name: str,
    horizon_days: int,
    entry_delay_days: int,
    price_wide: pd.DataFrame,
) -> pd.DataFrame:
    """Run all models, build the per-factor 'best monotone' table for one horizon."""
    # 1. Per-model: load + aggregate to (filing, factor)
    per_model_factor = {}
    for spec in MODEL_SPECS:
        model_name = spec[0] if isinstance(spec, tuple) else spec
        try:
            df = load_model_data(spec, test_start=TEST_START, test_end=TEST_END)
        except Exception as e:
            print(f"  [skip {model_name}] {e}")
            continue
        per_model_factor[model_name] = aggregate_filing_factor_labels(df)

    # 2. Compute excess returns ONCE per filing (model-independent).  Combine
    # all unique (Symbol, FilingDate) pairs across models, then look up.
    all_filings = pd.concat([
        df[["Symbol", "FilingDate"]] for df in per_model_factor.values()
    ]).drop_duplicates().reset_index(drop=True)
    excess = compute_filing_excess_return(all_filings, price_wide, horizon_days, entry_delay_days)
    excess["FilingDate"] = pd.to_datetime(excess["FilingDate"])

    # 3. Per (model, factor): monotone test
    per_model_factor_results = {}
    for model_name, factor_df in per_model_factor.items():
        factor_df = factor_df.copy()
        factor_df["FilingDate"] = pd.to_datetime(factor_df["FilingDate"])
        per_model_factor_results[model_name] = best_monotone_per_factor(
            factor_df, excess, model_name
        )

    # 4. For each parent factor: pick best monotone model, list other monotones
    rows = []
    parent_list = list(PARENT_FACTORS.keys()) if isinstance(PARENT_FACTORS, dict) else list(PARENT_FACTORS)
    for factor in parent_list:
        passing = [
            (m, res[factor]) for m, res in per_model_factor_results.items()
            if factor in res and res[factor]["passes"]
        ]
        if not passing:
            rows.append({
                "factor": factor, "best_model": "---",
                "neg_pct": np.nan, "neu_pct": np.nan, "pos_pct": np.nan,
                "spread_pct": np.nan, "also_monotone": "",
                "neg_n": 0, "neu_n": 0, "pos_n": 0,
            })
            continue
        passing.sort(key=lambda p: p[1]["spread"], reverse=True)
        best_model, best_res = passing[0]
        also = [m for m, _ in passing[1:]]
        rows.append({
            "factor": factor,
            "best_model": best_model,
            "neg_pct": round(best_res["neg"] * 100, 2),
            "neu_pct": round(best_res["neu"] * 100, 2),
            "pos_pct": round(best_res["pos"] * 100, 2),
            "spread_pct": round(best_res["spread"] * 100, 2),
            "also_monotone": ", ".join(also),
            "neg_n": best_res["neg_n"], "neu_n": best_res["neu_n"], "pos_n": best_res["pos_n"],
        })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    price_path = Path(DATA_DIR) / "daily_prices_2015_2026.csv"
    price_wide, _ = load_price_panel(str(price_path))

    for hname, hdays in HORIZONS.items():
        delay = ENTRY_DELAY[hname]
        print(f"\n=== Computing horizon {hname} (h={hdays} days, delay={delay}) ===")
        df = build_horizon_table(hname, hdays, delay, price_wide)

        # Print human-readable
        print(df.to_string(index=False))

        # Save CSV
        out_csv = OUTPUT_DIR / f"table0{'5' if hname=='1d' else '6'}_factor_monotonicity_{hname}.csv"
        df.to_csv(out_csv, index=False)
        print(f"Saved: {out_csv}")


if __name__ == "__main__":
    main()
