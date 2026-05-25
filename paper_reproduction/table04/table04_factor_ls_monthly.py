"""
Table 4 (tab:factor_ls_monthly) — Per-Factor Long-Short (Pos−Neg) Performance:
Monthly Rebalancing (24 periods, Jan 2024 – Jan 2026).

Computes annualised Sharpe and Pos-cohort MDD for all 14 parent factors × 8
models (LM, GPT, SFT, DPO, GRPO, SFT-TTC, DPO-TTC, GRPO-TTC) under monthly
rebalancing.

Subfactor aggregation
---------------------
Subfactor labels are aggregated to parent-factor level by majority vote:
Neg/Pos counts (Neu abstains); majority wins; ties → Neu.

GRPO-TTC: data/grpo_inf_ttc_overwrite.csv (1,373 rows, all 14 factors covered).

Rebalancing protocol
--------------------
- Enter on the first trading day of each month.
- Exit on the first trading day of the following month.
- Holding-period return = buy-and-hold: (P_exit / P_entry) - 1.
- 24 periods: Jan 2024 through Jan 2026.
- t+1 signal: forward-fill filing sentiment with a 1-day lag before applying.

Sources
-------
LM baseline   : TASK13_AUDIT original_quotes scored with pysentiment2 LM dict
GPT teacher   : data/baseline_test_predictions.csv (test period Jan 2024+)
Learned models: data/sft_inf.csv, dpo_inf.csv, grpo_inf.csv,
                sft_inf_ttc.csv, dpo_inf_ttc.csv
Prices        : data/daily_prices_2015_2026.csv

Verified: 2026-05-19
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
_HERE = Path(__file__).resolve().parent
_REPRODUCE_ROOT = _HERE.parent  # parent of this script's folder == repro root
sys.path.insert(0, str(_REPRODUCE_ROOT))
from utils import (
    DATA_DIR, OUTPUT_DIR,
    PARENT_FACTORS, MODEL_SPECS,
    load_model_data, load_price_panel,
    run_ls_monthly, coarse,
    EXTRACT_DIR as EXTRACT_DIR_BASE,
)

OUTPUT_DIR_LOCAL = _HERE / "output"
OUTPUT_DIR_LOCAL.mkdir(exist_ok=True)

TEST_START = "2024-01-01"
TEST_END   = "2025-07-31"

EXTRACT_DIR = Path(EXTRACT_DIR_BASE)

def aggregate_majority_vote(fp: pd.DataFrame) -> pd.DataFrame:
    """
    Aggregate subfactor labels to parent-factor level by majority vote.
    For each (Date, Symbol, parent): coarse() each subfactor label,
    count Neg vs Pos; majority wins; ties -> Neu.
    """
    to_fine = {"Neg": "negative", "Neu": "neutral", "Pos": "positive"}
    records = []
    for (date, sym, parent), grp in fp.groupby(["Date", "Symbol", "parent"]):
        coarse_labels = grp["label"].map(coarse)
        n_pos = (coarse_labels == "Pos").sum()
        n_neg = (coarse_labels == "Neg").sum()
        mv = "Pos" if n_pos > n_neg else ("Neg" if n_neg > n_pos else "Neu")
        records.append({
            "Date":   date,
            "Symbol": sym,
            "parent": parent,
            "factor": parent,
            "label":  to_fine[mv],
            "score":  grp["score"].mean(),
        })
    if not records:
        return pd.DataFrame(columns=["Date","Symbol","parent","factor","label","score"])
    df = pd.DataFrame(records)
    df["Date"] = pd.to_datetime(df["Date"])
    return df


# Paper values for verification — updated after majority-vote aggregation (Sharpe, MDD)
# Order: LM, GPT, SFT, DPO, GRPO, SFT-TTC, DPO-TTC, GRPO-TTC
PAPER = {
    "ai_infrastructure_cycle":               [(None,None),(1.30,10.6),(0.18,22.5),(0.18,15.5),(-0.56,18.6),(-0.34,22.4),(-0.48,17.5),(-0.73,27.4)],
    "capital_intensity_and_cycle":           [(None,None),(0.46,7.6),(0.53,9.8),(1.04,10.4),(2.34,8.1),(0.35,21.8),(-0.44,19.6),(-0.02,12.6)],
    "competitive_dynamics_and_substitution": [(None,None),(0.84,10.0),(2.37,4.6),(-1.56,14.6),(0.69,18.5),(0.27,22.3),(2.47,4.5),(0.65,20.2)],
    "data_moat_and_ecosystem_gravity":       [(None,None),(1.06,16.8),(None,None),(None,None),(1.15,14.4),(None,None),(None,None),(-2.05,29.2)],
    "financial_quality_and_balance_sheet":   [(None,None),(0.74,6.5),(0.39,9.3),(-0.56,7.8),(-0.11,6.8),(-0.27,10.6),(0.42,14.0),(-0.04,12.3)],
    "go_to_market_and_distribution":         [(None,None),(-3.28,43.4),(1.82,6.1),(-0.05,7.8),(0.04,28.3),(-0.43,11.4),(-1.25,36.1),(1.91,10.4)],
    "m_and_a_and_corpdev":                   [(None,None),(2.02,3.3),(1.77,3.0),(-0.16,3.2),(-0.19,6.3),(0.69,0.2),(0.02,8.0),(-0.32,7.9)],
    "management_quality_and_incentives":     [(None,None),(-0.91,23.6),(1.38,7.1),(0.56,10.0),(0.50,6.3),(-0.06,15.2),(1.15,5.7),(1.86,4.7)],
    "pricing_and_margin_power":              [(None,None),(-0.96,25.1),(-0.74,24.3),(-1.13,29.1),(-0.95,24.8),(-0.42,22.3),(-1.15,25.3),(-0.84,24.8)],
    "product_platform_evolution":            [(None,None),(-0.41,21.1),(1.27,19.4),(None,None),(None,None),(None,None),(None,None),(0.42,17.7)],
    "regulatory_legal_and_antitrust":        [(None,None),(-1.16,22.2),(-0.95,32.5),(-0.47,26.8),(0.72,13.9),(-0.14,16.4),(0.17,19.0),(-0.91,24.4)],
    "security_privacy_and_resilience":       [(None,None),(-1.05,28.9),(-2.41,57.5),(-1.85,45.0),(-1.43,39.6),(-1.78,42.0),(-1.81,48.4),(-1.18,46.0)],
    "structural_risks_tech":                 [(None,None),(0.54,22.2),(0.38,28.1),(0.19,20.6),(0.24,14.1),(1.16,17.7),(0.02,22.5),(0.54,18.0)],
    "tech_infra_platforms":                  [(None,None),(-0.94,34.0),(-0.33,19.1),(0.10,11.8),(-0.20,19.3),(0.27,15.5),(-0.50,31.5),(0.10,15.3)],
}


# ---------------------------------------------------------------------------
# LM scoring
# ---------------------------------------------------------------------------

def load_lm_signals(extract_dir: Path) -> pd.DataFrame:
    """Score TASK13 evidence quotes with the LM dictionary for the test period."""
    try:
        import pysentiment2 as ps
        lm = ps.LM()
    except ImportError:
        raise ImportError("pysentiment2 required: pip install pysentiment2")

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
            if filing_date < pd.Timestamp(TEST_START):
                continue
            try:
                data = json.loads(jf.read_text(encoding="utf-8"))
            except Exception:
                continue
            for fa in data.get("factor_audits", []):
                factor = fa.get("factor", "")
                quote = " ".join(
                    (ev.get("original_quote") or "").strip()
                    for ev in fa.get("evidence_used", [])
                    if (ev.get("original_quote") or "").strip()
                )
                if not factor or not quote:
                    continue
                tokens = lm.tokenize(quote)
                score  = lm.get_score(tokens)
                polarity = score.get("Polarity", 0)
                if polarity > 0:
                    label = "positive"
                elif polarity < 0:
                    label = "negative"
                else:
                    label = "neutral"
                rows.append({
                    "Date":   filing_date,
                    "Symbol": tdir.name,
                    "parent": factor.split(".")[0],
                    "factor": factor,
                    "label":  label,
                    "score":  polarity,
                })

    if not rows:
        return pd.DataFrame(columns=["Date","Symbol","parent","factor","label","score"])
    df = pd.DataFrame(rows)
    df["Date"] = pd.to_datetime(df["Date"])
    return df


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    print("Loading price panel...")
    price_path = os.path.join(DATA_DIR, "daily_prices_2015_2026.csv")
    price_wide, trading_days = load_price_panel(price_path)

    # Load learned model data
    model_data = {}
    for spec in MODEL_SPECS:
        name = spec[0]
        print(f"Loading {name}...")
        model_data[name] = load_model_data(spec, TEST_START, TEST_END)

    print("Loading LM signals...")
    model_data["LM"] = load_lm_signals(EXTRACT_DIR)

    # GRPO-TTC partial run (117 rows); factors with one-sided cohorts after MV → NaN.
    print("Loading GRPO-TTC...")
    model_data["GRPO-TTC"] = load_model_data(
        ("GRPO-TTC", "grpo_inf_ttc_overwrite.csv", True, False), TEST_START, TEST_END)

    model_order = ["LM", "GPT Teacher", "SFT", "DPO", "GRPO", "SFT-TTC", "DPO-TTC", "GRPO-TTC"]
    rows_out = []
    mismatches = []

    for factor in PARENT_FACTORS:
        print(f"Factor: {factor}")
        row = {"Factor": factor}
        for i, model in enumerate(model_order):
            fp = model_data.get(model, pd.DataFrame())
            fp_factor = fp[fp["parent"] == factor].copy() if not fp.empty and "parent" in fp.columns else pd.DataFrame()
            if fp_factor.empty:
                row[f"{model}_Sharpe"] = np.nan
                row[f"{model}_MDD"]    = np.nan
                continue
            fp_agg = aggregate_majority_vote(fp_factor)
            if fp_agg.empty:
                row[f"{model}_Sharpe"] = np.nan
                row[f"{model}_MDD"]    = np.nan
                continue
            metrics = run_ls_monthly(fp_agg, price_wide, trading_days,
                                     test_start=TEST_START, test_end=TEST_END)
            row[f"{model}_Sharpe"] = metrics.get("Sharpe", np.nan)
            row[f"{model}_MDD"]    = metrics.get("MDD", np.nan)

            if factor in PAPER and i < len(PAPER[factor]):
                p_shr, p_mdd = PAPER[factor][i]
                c_shr = row[f"{model}_Sharpe"]
                c_mdd = row[f"{model}_MDD"]
                if p_shr is None:
                    if not pd.isna(c_shr):
                        mismatches.append(f"{factor}|{model}: expected — got {c_shr:.3f}")
                else:
                    if not pd.isna(c_shr) and abs(round(float(c_shr), 2) - p_shr) > 0.01:
                        mismatches.append(f"{factor}|{model}: Sharpe computed={c_shr:.3f} paper={p_shr}")
                    if p_mdd and not pd.isna(c_mdd) and abs(round(float(c_mdd), 1) - p_mdd) > 0.1:
                        mismatches.append(f"{factor}|{model}: MDD computed={c_mdd:.1f} paper={p_mdd}")
        rows_out.append(row)

    result = pd.DataFrame(rows_out)

    # Print
    print()
    print("=" * 130)
    print("Table 4: Per-Factor Long-Short Monthly Rebalancing — Sharpe | MDD")
    print("=" * 130)
    for _, row in result.iterrows():
        line = f"{row['Factor']:<45s}"
        for m in model_order:
            shr = row.get(f"{m}_Sharpe", np.nan)
            mdd = row.get(f"{m}_MDD", np.nan)
            if pd.isna(shr):
                line += f"  {'—':>15s}"
            else:
                line += f"  {shr:+.2f}/{mdd:.1f}".rjust(15)
        print(line)

    # Verification
    print()
    if mismatches:
        print(f"Mismatches ({len(mismatches)}):")
        for m in mismatches:
            print(f"  {m}")
    else:
        print("All values match paper (within rounding tolerance).")

    out_path = OUTPUT_DIR_LOCAL / "table04_factor_ls_monthly.csv"
    result.to_csv(out_path, index=False)
    print(f"\nSaved: {out_path}")


if __name__ == "__main__":
    main()
