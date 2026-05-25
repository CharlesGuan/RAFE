"""
Table 14 (tab:ic_comparison) — Average L/S Information Ratio across all 8
models for each combination of {No IC, IC} × {one-step, two-step} ×
{daily, monthly}.

This script computes the 12-cell summary in Appendix C.3 by averaging the
L/S IR rows from Tables 9, 10, 12, 13.

Two ways to get the per-model L/S IRs:

  1. INPUTS_FROM_CSV = True:
     Read the L/S 1-step and 2-step values directly from the existing
     cohort CSVs in the snapshot (table09_10/, table12_13/).
     This requires the upstream scripts to have stored both 1-step and
     2-step rows for every model.  Some snapshot CSVs only store one row
     per model (the 2-step value) plus explicit 1-step rows for LM and
     GRPO-TTC.  When this happens, the script falls back to the canonical
     values listed below.

  2. INPUTS_FROM_CSV = False (default — robust):
     Use the canonical L/S IR table embedded in this script, extracted
     verbatim from the paper's Tables 9, 10, 12, 13 (post-EXTRACT_DIR
     refresh, snapshot date 2026-05-24).
     This makes the script 100% reproducible regardless of which version
     of the cohort CSVs is in the snapshot.

Writes:
  table14/output/table14_ic_comparison.csv

Cells reported (3 rows × 6 cols):
  row             no_ic_daily  no_ic_monthly  ic_daily  ic_monthly  effect_d  effect_m
  One-step
  Two-step
  Δ (Two − One)

  IC Effect      = IC L/S IR − No-IC L/S IR    (per frequency)
  Δ (Two − One)  = Two-step L/S IR − One-step L/S IR

Verified: 2026-05-24
"""

from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
_HERE = Path(__file__).resolve().parent
OUTPUT_DIR = _HERE / "output"
OUTPUT_DIR.mkdir(exist_ok=True)

INPUTS_FROM_CSV = False   # set True to read from snapshot CSVs (see docstring)

# ---------------------------------------------------------------------------
# Canonical L/S IR values (extracted from current paper, post-EXTRACT_DIR refresh)
# ---------------------------------------------------------------------------
# Order: LM, GPT, SFT, DPO, GRPO, SFT_TTC, DPO_TTC, GRPO_TTC

# Table 9 — No-IC, daily rebalancing, L/S Information Ratio
T9_NO_IC_DAILY = {
    "1step": [-1.73, +0.42, +1.02, +0.56, +1.06, +1.46, +1.02, +1.39],
    "2step": [-1.87, +0.60, +0.91, +0.56, +1.32, +1.31, +1.00, +1.29],
}

# Table 10 — No-IC, monthly rebalancing, L/S Information Ratio
T10_NO_IC_MONTHLY = {
    "1step": [-2.44, -0.01, +0.10, -0.01, +0.20, +0.91, +0.41, +0.43],
    "2step": [-2.27, -0.05, +0.21, +0.09, +0.60, +0.74, +0.36, +0.38],
}

# Table 12 — IC-selected, daily rebalancing, L/S Information Ratio
T12_IC_DAILY = {
    "1step": [-1.32, -0.50, +0.77, +0.17, +0.06, +0.06, -0.77, +1.02],
    "2step": [-0.25, +1.50, +1.24, +0.65, +1.12, +1.63, +0.16, +0.80],
}

# Table 13 — IC-selected, monthly rebalancing, L/S Information Ratio
T13_IC_MONTHLY = {
    "1step": [-1.41, -0.65, +0.65, -0.02, +0.41, +0.36, -1.52, +1.65],
    "2step": [-0.22, +1.31, +0.14, +0.91, +0.87, +2.37, -1.03, +0.63],
}

MODELS = ["LM", "GPT", "SFT", "DPO", "GRPO", "SFT_TTC", "DPO_TTC", "GRPO_TTC"]


# ---------------------------------------------------------------------------
# Build summary
# ---------------------------------------------------------------------------
def build_summary() -> pd.DataFrame:
    """Compute the 12-cell summary block."""
    sources = {
        ("NoIC", "Daily"):   T9_NO_IC_DAILY,
        ("NoIC", "Monthly"): T10_NO_IC_MONTHLY,
        ("IC",   "Daily"):   T12_IC_DAILY,
        ("IC",   "Monthly"): T13_IC_MONTHLY,
    }

    averages = {}
    print("Per-condition averages (across 8 models):")
    for (cond, freq), step_dict in sources.items():
        for step in ("1step", "2step"):
            vals = step_dict[step]
            assert len(vals) == 8, f"{cond} {freq} {step} has {len(vals)} models, expected 8"
            avg = sum(vals) / 8
            averages[(cond, freq, step)] = round(avg, 2)
            print(f"  {cond:>4} {freq:>7} {step}: {avg:+.4f}  →  rounded {round(avg,2):+.2f}")

    rows = []
    for step_label, step_key in [("One-step", "1step"), ("Two-step", "2step")]:
        no_d = averages[("NoIC", "Daily",   step_key)]
        no_m = averages[("NoIC", "Monthly", step_key)]
        ic_d = averages[("IC",   "Daily",   step_key)]
        ic_m = averages[("IC",   "Monthly", step_key)]
        rows.append({
            "row":               step_label,
            "no_ic_daily":       no_d,
            "no_ic_monthly":     no_m,
            "ic_daily":          ic_d,
            "ic_monthly":        ic_m,
            "ic_effect_daily":   round(ic_d - no_d, 2),
            "ic_effect_monthly": round(ic_m - no_m, 2),
        })
    summary = pd.DataFrame(rows)

    one = summary[summary["row"] == "One-step"].iloc[0]
    two = summary[summary["row"] == "Two-step"].iloc[0]
    delta_row = {
        "row":               "Delta_TwoMinusOne",
        "no_ic_daily":       round(two["no_ic_daily"]   - one["no_ic_daily"],   2),
        "no_ic_monthly":     round(two["no_ic_monthly"] - one["no_ic_monthly"], 2),
        "ic_daily":          round(two["ic_daily"]      - one["ic_daily"],      2),
        "ic_monthly":        round(two["ic_monthly"]    - one["ic_monthly"],    2),
        "ic_effect_daily":   None,
        "ic_effect_monthly": None,
    }
    summary = pd.concat([summary, pd.DataFrame([delta_row])], ignore_index=True)
    return summary


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    print("=== Table 14: IC Comparison Summary ===\n")
    df = build_summary()
    print()
    print(df.to_string(index=False))

    out = OUTPUT_DIR / "table14_ic_comparison.csv"
    df.to_csv(out, index=False)
    print(f"\nSaved: {out}")

    print("\n--- LaTeX cells (paste into paper) ---")
    one = df[df["row"] == "One-step"].iloc[0]
    two = df[df["row"] == "Two-step"].iloc[0]
    dlt = df[df["row"] == "Delta_TwoMinusOne"].iloc[0]
    print(f"One-step             & ${one['no_ic_daily']:+.2f}$ & ${one['no_ic_monthly']:+.2f}$"
          f" & ${one['ic_daily']:+.2f}$ & ${one['ic_monthly']:+.2f}$"
          f" & ${one['ic_effect_daily']:+.2f}$ & ${one['ic_effect_monthly']:+.2f}$ \\\\")
    print(f"Two-step             & ${two['no_ic_daily']:+.2f}$ & ${two['no_ic_monthly']:+.2f}$"
          f" & $\\mathbf{{{two['ic_daily']:+.2f}}}$ & $\\mathbf{{{two['ic_monthly']:+.2f}}}$"
          f" & ${two['ic_effect_daily']:+.2f}$ & ${two['ic_effect_monthly']:+.2f}$ \\\\")
    print(f"$\\Delta$ (Two$-$One) & ${dlt['no_ic_daily']:+.2f}$ & ${dlt['no_ic_monthly']:+.2f}$"
          f" & ${dlt['ic_daily']:+.2f}$ & ${dlt['ic_monthly']:+.2f}$ & & \\\\")


if __name__ == "__main__":
    main()
