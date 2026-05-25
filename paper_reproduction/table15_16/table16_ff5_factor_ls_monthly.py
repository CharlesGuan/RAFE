"""
Table 16 (tab:ff5_monthly) — FF5-adjusted annualised alpha (%) for per-factor
Pos-Neg L/S spread, monthly rebalancing (24 periods, Jan 2024 – Jan 2026).

Regression:  r_t = alpha + beta_MKT*MKT-RF + ... + eps_t
RF=0. HAC SEs with lag=1 (non-overlapping monthly periods).
LM baseline added as first model column.

Sources
-------
GPT teacher   : data/Extract/ TASK13_AUDIT JSON files
Learned models: data/sft_inf.csv, dpo_inf.csv, grpo_inf.csv,
                sft_inf_ttc.csv, dpo_inf_ttc.csv
LM baseline   : TASK13_AUDIT evidence_used scored with pysentiment2 LM dict
Prices        : data/daily_prices_2015_2026.csv
FF5 monthly   : downloaded from Ken French data library

Verified: 2026-05-18
"""

from __future__ import annotations

import io
import json
import os
import sys
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm

_HERE = Path(__file__).resolve().parent
_REPRODUCE_ROOT = _HERE.parent  # parent of this script's folder == repro root
sys.path.insert(0, str(_REPRODUCE_ROOT))
from utils import (
    DATA_DIR, MODEL_SPECS, PARENT_FACTORS,
    load_model_data, load_price_panel,
    forward_fill_v2, first_trading_days,
    EXTRACT_DIR as EXTRACT_DIR_BASE,
)

OUTPUT_DIR_LOCAL = _HERE / "output"
OUTPUT_DIR_LOCAL.mkdir(exist_ok=True)

TEST_START = "2024-01-01"
TEST_END   = "2025-07-31"
MIN_OBS    = 8
LAG        = 1

EXTRACT_DIR = Path(EXTRACT_DIR_BASE)

FACTOR_DISPLAY = {
    "ai_infrastructure_cycle":               "AI Infra Cycle",
    "capital_intensity_and_cycle":           "Capital Intensity",
    "competitive_dynamics_and_substitution": "Competitive Dynamics",
    "data_moat_and_ecosystem_gravity":       "Data Moat",
    "financial_quality_and_balance_sheet":   "Financial Quality",
    "go_to_market_and_distribution":         "Go-to-Market",
    "m_and_a_and_corpdev":                   r"M\&A / CorpDev",
    "management_quality_and_incentives":     r"Mgmt.\ Quality",
    "pricing_and_margin_power":              r"Pricing \& Margin",
    "product_platform_evolution":            "Product Platform",
    "regulatory_legal_and_antitrust":        "Regulatory / Legal",
    "security_privacy_and_resilience":       "Security / Privacy",
    "structural_risks_tech":                 "Structural Risks",
    "tech_infra_platforms":                  "Tech Infra",
}

MODEL_ORDER = ["LM", "GPT Teacher", "SFT", "DPO", "GRPO", "SFT-TTC", "DPO-TTC", "GRPO-TTC"]
MODEL_LATEX = {
    "LM":          "LM",
    "GPT Teacher": "GPT",
    "SFT":         "SFT",
    "DPO":         "DPO",
    "GRPO":        "GRPO",
    "SFT-TTC":     r"SFT$_\text{TTC}$",
    "DPO-TTC":     r"DPO$_\text{TTC}$",
    "GRPO-TTC":    r"GRPO$_\text{TTC}$",
}


# ---------------------------------------------------------------------------
# FF5 monthly data
# ---------------------------------------------------------------------------

def fetch_ff5_monthly():
    url = ("https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/"
           "F-F_Research_Data_5_Factors_2x3_CSV.zip")
    with urllib.request.urlopen(url, timeout=60) as r:
        z = zipfile.ZipFile(io.BytesIO(r.read()))
        fname = [n for n in z.namelist() if n.endswith(".csv")][0]
        txt = z.read(fname).decode("utf-8")
    lines = []
    for line in txt.split("\n"):
        s = line.strip()
        if not s: continue
        parts = s.split(",")
        if len(parts) >= 7 and parts[0].strip().isdigit() and len(parts[0].strip()) == 6:
            lines.append(s)
    df = pd.read_csv(io.StringIO("\n".join(lines)), header=None,
                     names=["Date","Mkt-RF","SMB","HML","RMW","CMA","RF"])
    df["Date"] = pd.to_datetime(df["Date"].astype(str).str.strip(), format="%Y%m")
    df = df.set_index("Date").apply(pd.to_numeric, errors="coerce") / 100
    return df


# ---------------------------------------------------------------------------
# LM signal loading
# ---------------------------------------------------------------------------

def load_lm_signals(extract_dir: Path) -> pd.DataFrame:
    try:
        import pysentiment2 as ps
        lm = ps.LM()
    except ImportError:
        raise ImportError("pip install pysentiment2")
    rows = []
    for tdir in sorted(extract_dir.iterdir()):
        if not tdir.is_dir(): continue
        ticker = tdir.name
        for jf in tdir.glob("*_TASK13_AUDIT.json"):
            parts = jf.name.split("_")
            try:
                m, d, y = parts[1].split("-")
                filing_date = pd.Timestamp(f"{y}-{m}-{d}")
            except Exception:
                continue
            if filing_date < pd.Timestamp(TEST_START): continue
            try:
                data = json.loads(jf.read_text(encoding="utf-8"))
            except Exception:
                continue
            for fa in data.get("factor_audits", []):
                factor = fa.get("factor", "")
                if not factor: continue
                eu_list = fa.get("evidence_used") or []
                quotes = ([eu.get("original_quote","").strip() for eu in eu_list
                           if isinstance(eu, dict)] if isinstance(eu_list, list)
                          else ([eu_list.strip()] if isinstance(eu_list, str) else []))
                quotes = [q for q in quotes if q]
                if not quotes: continue
                pol   = lm.get_score(lm.tokenize(" ".join(quotes))).get("Polarity", 0)
                label = "positive" if pol > 0 else ("negative" if pol < 0 else "neutral")
                rows.append({"Date": filing_date, "Symbol": ticker,
                             "parent": factor.split(".")[0], "factor": factor,
                             "label": label, "score": pol})
    if not rows:
        return pd.DataFrame(columns=["Date","Symbol","parent","factor","label","score"])
    df = pd.DataFrame(rows); df["Date"] = pd.to_datetime(df["Date"]); return df


# ---------------------------------------------------------------------------
# Monthly L/S series and FF5 regression
# ---------------------------------------------------------------------------

def factor_ls_monthly(fp_factor, price_wide, trading_days):
    cp, _ = forward_fill_v2(fp_factor, trading_days, delay=1,
                             test_start=TEST_START, test_end=TEST_END)
    ftds = first_trading_days(trading_days, TEST_START, TEST_END)
    spreads = {}
    for i in range(len(ftds) - 1):
        entry, exit_ = ftds[i], ftds[i+1]
        if entry not in cp.index: continue
        price_sub = price_wide.loc[entry:exit_]
        if len(price_sub) < 2: continue
        period_ret = (price_sub.iloc[-1] / price_sub.iloc[0]) - 1.0
        avail = period_ret.dropna().index
        pos_t = [t for t in cp.columns if cp.loc[entry, t] == "Pos" and t in avail]
        neg_t = [t for t in cp.columns if cp.loc[entry, t] == "Neg" and t in avail]
        if pos_t and neg_t:
            spreads[entry] = period_ret[pos_t].mean() - period_ret[neg_t].mean()
    return pd.Series(spreads)


def run_ff5(ret_series, ff5):
    # Align monthly portfolio dates to month-start for FF5 join
    s = ret_series.copy()
    if len(s) == 0:
        return None
    s.index = pd.DatetimeIndex(s.index).to_period("M").to_timestamp()
    df = pd.DataFrame({"ret": s}).join(ff5, how="inner").dropna()
    if len(df) < MIN_OBS:
        return None
    y = df["ret"]
    X = sm.add_constant(df[["Mkt-RF", "SMB", "HML", "RMW", "CMA"]])
    try:
        res = sm.OLS(y, X).fit(cov_type="HAC", cov_kwds={"maxlags": LAG})
    except Exception:
        return None
    return {
        "alpha": res.params["const"] * 12 * 100,
        "t":     res.tvalues["const"],
        "p":     res.pvalues["const"],
        "b_mkt": res.params["Mkt-RF"],
        "n":     len(df),
    }


def sig_star(p):
    if p < 0.001: return "***"
    if p < 0.01:  return "**"
    if p < 0.05:  return "*"
    if p < 0.10:  return "~"
    return ""


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    print("Fetching FF5 monthly data...")
    ff5 = fetch_ff5_monthly()

    print("Loading price panel...")
    price_wide, trading_days = load_price_panel(
        os.path.join(DATA_DIR, "daily_prices_2015_2026.csv"))

    print("Loading LM signals...")
    lm_fp = load_lm_signals(EXTRACT_DIR)

    factors = list(FACTOR_DISPLAY.keys())
    results = {f: {} for f in factors}

    # LM
    print("Processing LM...")
    for factor in factors:
        fp_f = lm_fp[lm_fp["parent"] == factor].copy()
        if fp_f.empty:
            results[factor]["LM"] = None; continue
        ls = factor_ls_monthly(fp_f, price_wide, trading_days)
        results[factor]["LM"] = run_ff5(ls, ff5)

    # Learned models + GPT
    for spec in MODEL_SPECS:
        name = spec[0]
        print(f"Processing {name}...")
        fp_all = load_model_data(spec, TEST_START, TEST_END)
        for factor in factors:
            fp_f = fp_all[fp_all["parent"] == factor].copy() if not fp_all.empty else pd.DataFrame()
            if fp_f.empty:
                results[factor][name] = None; continue
            ls = factor_ls_monthly(fp_f, price_wide, trading_days)
            results[factor][name] = run_ff5(ls, ff5)

    # GRPO-TTC
    print("Processing GRPO-TTC...")
    grpo_ttc_all = load_model_data(
        ("GRPO-TTC", "grpo_inf_ttc_overwrite.csv", True, False), TEST_START, TEST_END)
    for factor in factors:
        fp_f = grpo_ttc_all[grpo_ttc_all["parent"] == factor].copy() if not grpo_ttc_all.empty else pd.DataFrame()
        if fp_f.empty:
            results[factor]["GRPO-TTC"] = None; continue
        ls = factor_ls_monthly(fp_f, price_wide, trading_days)
        results[factor]["GRPO-TTC"] = run_ff5(ls, ff5)

    # Print
    print("\n" + "=" * 130)
    print("Table 16: FF5 Factor-Level L/S Alpha — Monthly Rebalancing")
    print("=" * 130)
    hdr = f"{'Factor':<28}"
    for m in MODEL_ORDER:
        hdr += f"  {m:>20}"
    print(hdr); print("-" * 130)
    for factor in factors:
        fdisp = FACTOR_DISPLAY[factor]
        row = f"{fdisp:<28}"
        best_m = None; best_a = -np.inf
        for m in MODEL_ORDER:
            r = results[factor].get(m)
            if r is not None and r["alpha"] > best_a:
                best_a = r["alpha"]; best_m = m
        for m in MODEL_ORDER:
            r = results[factor].get(m)
            if r is None:
                row += f"  {'---':>20}"
            else:
                sign = "+" if r["alpha"] >= 0 else ""
                s = f"{sign}{r['alpha']:.0f}{sig_star(r['p'])} [{r['t']:+.2f}]"
                marker = "*" if m == best_m else " "
                row += f"  {marker}{s:>19}"
        print(row)

    # Save CSV
    rows_out = []
    for factor in factors:
        for m in MODEL_ORDER:
            r = results[factor].get(m)
            rows_out.append({
                "factor": factor, "model": m,
                "alpha": r["alpha"] if r else np.nan,
                "t":     r["t"]     if r else np.nan,
                "p":     r["p"]     if r else np.nan,
                "b_mkt": r["b_mkt"] if r else np.nan,
                "n":     r["n"]     if r else 0,
            })
    df_out = pd.DataFrame(rows_out)
    csv_path = OUTPUT_DIR_LOCAL / "table16_ff5_factor_ls_monthly.csv"
    df_out.to_csv(csv_path, index=False)
    print(f"\nSaved: {csv_path}")
    return results


if __name__ == "__main__":
    main()
