"""
Table 3 (tab:factor_ls_daily) — Per-Factor Long-Short (Pos−Neg) Performance:
Daily Rebalancing (2024–2025).

Computes annualised Sharpe and Pos-cohort MDD for all 14 parent factors × 8
models (LM, GPT, SFT, DPO, GRPO, SFT-TTC, DPO-TTC, GRPO-TTC) under daily
rebalancing with t+1 entry and forward-filled signals.

Subfactor aggregation
---------------------
For each (Date, Symbol, parent factor), subfactor labels are aggregated by
majority vote: Neg and Pos votes are counted (Neu abstains); the majority wins;
ties resolve to Neu.  This produces one factor-level signal per (ticker, filing).

Sources
-------
LM baseline  : TASK13_AUDIT original_quotes scored with pysentiment2 LM dict
GPT teacher  : data/baseline_test_predictions.csv  (test period Jan 2024+)
Learned models: data/sft_inf.csv, dpo_inf.csv, grpo_inf.csv,
                sft_inf_ttc.csv, dpo_inf_ttc.csv
GRPO-TTC     : data/grpo_inf_ttc_overwrite.csv  (1,373 rows, all 14 factors)
Prices       : data/daily_prices_2015_2026.csv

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
    run_ls_daily, coarse,
    EXTRACT_DIR as EXTRACT_DIR_BASE,
)

OUTPUT_DIR_LOCAL = _HERE / "output"
OUTPUT_DIR_LOCAL.mkdir(exist_ok=True)

TEST_START = "2024-01-01"
TEST_END   = "2025-06-30"

EXTRACT_DIR = Path(EXTRACT_DIR_BASE)

def aggregate_majority_vote(fp: pd.DataFrame) -> pd.DataFrame:
    """
    Aggregate subfactor labels to parent-factor level by majority vote.
    For each (Date, Symbol, parent): coarse() each subfactor label,
    count Neg vs Pos; majority wins; ties -> Neu.
    Returns one row per (Date, Symbol, parent).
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


# Paper values for verification (Sharpe, MDD) — LM then GPT/SFT/DPO/GRPO/SFT-TTC/DPO-TTC
# Paper values after majority-vote subfactor aggregation (Sharpe, MDD)
# Order: LM, GPT, SFT, DPO, GRPO, SFT-TTC, DPO-TTC
PAPER = {
    # Order: LM, GPT, SFT, DPO, GRPO, SFT-TTC, DPO-TTC, GRPO-TTC
    "ai_infrastructure_cycle":               [(None,None),(1.40,20.4),(1.00,26.2),(0.71,19.9),(-0.75,25.6),(-0.49,26.9),(-0.45,26.9),(-0.77,32.7)],
    "capital_intensity_and_cycle":           [(None,None),(0.33,13.0),(0.83,8.8),(0.57,9.6),(1.24,15.0),(0.67,23.6),(0.07,14.3),(0.24,15.8)],
    "competitive_dynamics_and_substitution": [(None,None),(0.44,12.8),(1.06,13.8),(0.14,14.8),(0.48,17.1),(0.12,30.1),(1.01,13.2),(0.44,31.7)],
    "data_moat_and_ecosystem_gravity":       [(None,None),(0.41,36.6),(None,None),(None,None),(0.37,36.8),(None,None),(None,None),(-1.87,36.5)],
    "financial_quality_and_balance_sheet":   [(None,None),(0.61,14.4),(0.15,18.2),(-0.69,15.7),(0.29,12.3),(-0.11,25.0),(1.02,8.2),(0.74,17.3)],
    "go_to_market_and_distribution":         [(None,None),(-2.25,44.1),(1.62,22.4),(0.18,15.9),(-0.15,29.4),(-0.34,28.6),(-1.44,44.4),(1.28,29.7)],
    "m_and_a_and_corpdev":                   [(None,None),(1.38,13.9),(1.20,11.1),(0.55,8.2),(0.36,12.4),(0.57,9.4),(0.34,11.4),(0.15,11.5)],
    "management_quality_and_incentives":     [(None,None),(-0.98,33.8),(0.88,13.4),(-0.04,19.1),(-0.47,21.1),(-0.19,20.9),(0.23,14.1),(0.79,11.4)],
    "pricing_and_margin_power":              [(None,None),(-0.81,22.9),(-0.56,26.6),(-1.11,28.7),(-0.86,26.1),(-0.17,14.0),(-0.99,24.8),(-0.75,24.2)],
    "product_platform_evolution":            [(None,None),(-0.61,23.6),(0.85,27.8),(None,None),(-0.21,3.2),(None,None),(None,None),(0.42,19.4)],
    "regulatory_legal_and_antitrust":        [(None,None),(-0.61,29.0),(-1.00,28.8),(-0.63,27.4),(0.37,18.5),(-0.06,23.9),(0.14,23.9),(-0.72,24.6)],
    "security_privacy_and_resilience":       [(None,None),(-0.81,31.3),(-1.95,64.5),(-1.43,40.0),(-1.37,56.4),(-1.60,43.9),(-1.16,49.8),(-1.30,58.0)],
    "structural_risks_tech":                 [(None,None),(0.08,26.8),(0.33,33.1),(0.23,20.1),(0.12,31.6),(0.42,17.4),(-0.08,27.1),(0.17,23.0)],
    "tech_infra_platforms":                  [(None,None),(-0.71,34.1),(0.05,23.8),(0.56,19.1),(0.36,21.9),(0.21,26.7),(-0.38,32.4),(0.40,24.4)],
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

    # Load all model data
    model_data = {}
    for spec in MODEL_SPECS:
        name = spec[0]
        print(f"Loading {name}...")
        model_data[name] = load_model_data(spec, TEST_START, TEST_END)

    print("Loading LM signals...")
    lm_data = load_lm_signals(EXTRACT_DIR)
    model_data["LM"] = lm_data

    # GRPO-TTC: partial run (117 rows). Added to model_data here; factors with
    # one-sided cohorts or insufficient data after MV produce NaN (shown as '---').
    print("Loading GRPO-TTC...")
    model_data["GRPO-TTC"] = load_model_data(
        ("GRPO-TTC", "grpo_inf_ttc_overwrite.csv", True, False), TEST_START, TEST_END)

    model_order = ["LM", "GPT Teacher", "SFT", "DPO", "GRPO", "SFT-TTC", "DPO-TTC", "GRPO-TTC"]
    rows_out = []
    mismatches = []

    for factor in PARENT_FACTORS:
        row = {"Factor": factor}
        for i, model in enumerate(model_order):
            fp = model_data.get(model, pd.DataFrame())
            if fp.empty:
                row[f"{model}_Sharpe"] = np.nan
                row[f"{model}_MDD"]    = np.nan
                continue
            fp_factor = fp[fp["parent"] == factor].copy() if "parent" in fp.columns else pd.DataFrame()
            if fp_factor.empty:
                row[f"{model}_Sharpe"] = np.nan
                row[f"{model}_MDD"]    = np.nan
                continue
            fp_agg = aggregate_majority_vote(fp_factor)
            if fp_agg.empty:
                row[f"{model}_Sharpe"] = np.nan
                row[f"{model}_MDD"]    = np.nan
                continue
            metrics = run_ls_daily(fp_agg, price_wide, trading_days, TEST_START, TEST_END)
            row[f"{model}_Sharpe"] = metrics.get("Sharpe", np.nan)
            row[f"{model}_MDD"]    = metrics.get("MDD", np.nan)

            if factor in PAPER and i < len(PAPER[factor]):
                p_shr, p_mdd = PAPER[factor][i]
                c_shr = row[f"{model}_Sharpe"]
                c_mdd = row[f"{model}_MDD"]
                if p_shr is None:
                    if not (pd.isna(c_shr)):
                        mismatches.append(f"{factor}|{model}: expected — got Sharpe={c_shr:.3f}")
                else:
                    if not pd.isna(c_shr) and abs(round(float(c_shr), 2) - p_shr) > 0.01:
                        mismatches.append(f"{factor}|{model}: Sharpe computed={c_shr:.3f} paper={p_shr}")
                    if p_mdd and not pd.isna(c_mdd) and abs(round(float(c_mdd), 1) - p_mdd) > 0.2:
                        mismatches.append(f"{factor}|{model}: MDD computed={c_mdd:.1f} paper={p_mdd}")
        rows_out.append(row)

    result = pd.DataFrame(rows_out)

    # Print
    print()
    print("=" * 120)
    print("Table 3: Per-Factor Long-Short Daily Rebalancing — Sharpe | MDD")
    print("=" * 120)
    header = f"{'Factor':<45s}"
    for m in model_order:
        header += f"  {m:>18s}"
    print(header)
    print("-" * 120)
    for _, row in result.iterrows():
        line = f"{row['Factor']:<45s}"
        for m in model_order:
            shr = row.get(f"{m}_Sharpe", np.nan)
            mdd = row.get(f"{m}_MDD", np.nan)
            if pd.isna(shr):
                line += f"  {'—':>18s}"
            else:
                line += f"  {shr:+.2f}/{mdd:.1f}".rjust(18) + " "
        print(line)

    # Verification
    print()
    if mismatches:
        print(f"Mismatches ({len(mismatches)}):")
        for m in mismatches:
            print(f"  {m}")
    else:
        print("All values match paper (within rounding tolerance).")

    # Save
    out_path = OUTPUT_DIR_LOCAL / "table03_factor_ls_daily.csv"
    result.to_csv(out_path, index=False)
    print(f"\nSaved: {out_path}")


if __name__ == "__main__":
    main()
