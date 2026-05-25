"""
Table 15 (tab:ff5_daily) — FF5-adjusted annualised alpha (%) for per-factor
Pos-Neg L/S spread, daily rebalancing (2024-2025).

Regression:  r_t = alpha + beta_MKT*MKT-RF + beta_SMB*SMB + beta_HML*HML
                       + beta_RMW*RMW + beta_CMA*CMA + eps_t
RF=0 (self-financing L/S spread). HAC SEs with lag=21.

LM baseline added as first model column.
Bold = highest (most positive) alpha per factor row across all models.

Sources
-------
GPT teacher   : data/Extract/ TASK13_AUDIT JSON files
Learned models: data/sft_inf.csv, dpo_inf.csv, grpo_inf.csv,
                sft_inf_ttc.csv, dpo_inf_ttc.csv
LM baseline   : TASK13_AUDIT evidence_used scored with pysentiment2 LM dict
Prices        : data/daily_prices_2015_2026.csv
FF5 daily     : downloaded from Ken French data library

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
    forward_fill_v2,
    EXTRACT_DIR as EXTRACT_DIR_BASE,
)

OUTPUT_DIR_LOCAL = _HERE / "output"
OUTPUT_DIR_LOCAL.mkdir(exist_ok=True)

TEST_START = "2024-01-01"
TEST_END   = "2025-06-30"
MIN_OBS    = 30
LAG        = 21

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
# FF5 data
# ---------------------------------------------------------------------------

def fetch_ff5_daily():
    url = ("https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/"
           "F-F_Research_Data_5_Factors_2x3_daily_CSV.zip")
    with urllib.request.urlopen(url, timeout=60) as r:
        z = zipfile.ZipFile(io.BytesIO(r.read()))
        txt = z.read("F-F_Research_Data_5_Factors_2x3_daily.csv").decode("utf-8")
    lines = [l.strip() for l in txt.split("\n")
             if l.strip() and len(l.strip().split(",")) >= 7
             and l.strip().split(",")[0].strip().isdigit()
             and len(l.strip().split(",")[0].strip()) == 8]
    df = pd.read_csv(io.StringIO("\n".join(lines)), header=None,
                     names=["Date","Mkt-RF","SMB","HML","RMW","CMA","RF"])
    df["Date"] = pd.to_datetime(df["Date"].astype(str), format="%Y%m%d")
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
# L/S series and FF5 regression
# ---------------------------------------------------------------------------

def factor_ls_daily(fp_factor, price_wide, trading_days):
    cp, _ = forward_fill_v2(fp_factor, trading_days, delay=1,
                             test_start=TEST_START, test_end=TEST_END)
    start_dt, end_dt = pd.Timestamp(TEST_START), pd.Timestamp(TEST_END)
    ret   = price_wide.loc[start_dt:end_dt].pct_change().iloc[1:]
    cp_al = cp.reindex(ret.index)
    spreads = {}
    for date in ret.index:
        avail = ret.loc[date].dropna().index
        pos_t = [t for t in cp_al.columns if cp_al.loc[date, t] == "Pos" and t in avail]
        neg_t = [t for t in cp_al.columns if cp_al.loc[date, t] == "Neg" and t in avail]
        if pos_t and neg_t:
            spreads[date] = ret.loc[date, pos_t].mean() - ret.loc[date, neg_t].mean()
    return pd.Series(spreads)


def run_ff5(ret_series, ff5):
    df = pd.DataFrame({"ret": ret_series}).join(ff5, how="inner").dropna()
    if len(df) < MIN_OBS:
        return None
    y = df["ret"]
    X = sm.add_constant(df[["Mkt-RF", "SMB", "HML", "RMW", "CMA"]])
    try:
        res = sm.OLS(y, X).fit(cov_type="HAC", cov_kwds={"maxlags": LAG})
    except Exception:
        return None
    return {
        "alpha": res.params["const"] * 252 * 100,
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
# LaTeX output
# ---------------------------------------------------------------------------

def build_latex(results: dict) -> str:
    factors = list(FACTOR_DISPLAY.keys())
    models  = MODEL_ORDER

    # Find highest alpha per factor (for bold)
    def best_alpha(factor):
        vals = {m: results[factor].get(m) for m in models}
        valid = {m: v["alpha"] for m, v in vals.items() if v is not None}
        if not valid:
            return None
        return max(valid, key=lambda m: valid[m])

    n_models = len(models)
    col_spec = "l " + " ".join(["rr"] * n_models)

    lines = []
    lines.append(r"\begin{tabular}{" + col_spec + "}")
    lines.append(r"\toprule")

    # Header row 1: model names
    hdr1 = "Factor"
    for m in models:
        hdr1 += r"  & \multicolumn{2}{c}{" + MODEL_LATEX[m] + "}"
    hdr1 += r" \\"
    lines.append(hdr1)

    # Cmidrule
    cmir = ""
    for i, _ in enumerate(models):
        start = 2 + i * 2
        end   = start + 1
        cmir += rf"\cmidrule(lr){{{start}-{end}}}"
    lines.append(cmir)

    # Header row 2: alpha% [t] labels
    hdr2 = ""
    for m in models:
        hdr2 += r"  & \multicolumn{2}{c}{$\hat\alpha$\%\ $[t]$}"
    hdr2 += r" \\"
    lines.append(hdr2)
    lines.append(r"\midrule")

    for factor in factors:
        fdisp  = FACTOR_DISPLAY[factor]
        best_m = best_alpha(factor)

        # Alpha row
        alpha_row = fdisp
        beta_row  = ""
        for m in models:
            r = results[factor].get(m)
            if r is None:
                alpha_row += r"  & \multicolumn{2}{c}{---}"
                beta_row  += "  &  &"
            else:
                sign   = "+" if r["alpha"] >= 0 else ""
                star   = sig_star(r["p"])
                a_val  = f"{sign}{r['alpha']:.0f}{star}"
                sign_t = "+" if r["t"] >= 0 else ""
                t_val  = f"{sign_t}{r['t']:.2f}"
                sign_b = "+" if r["b_mkt"] >= 0 else ""
                b_val  = f"{sign_b}{r['b_mkt']:.2f}"
                if m == best_m:
                    a_val = r"\mathbf{" + a_val.replace("^","^").replace("~",r"^\sim") + "}"
                    alpha_row += r"  & \multicolumn{2}{c}{$" + a_val + "$}"
                else:
                    alpha_row += r"  & \multicolumn{2}{c}{$" + a_val + "$}"
                beta_row  += rf"  & $[{t_val}]$ & \textit{{${b_val}$}}"
        alpha_row += r" \\[-1pt]"
        beta_row  += r" \\[2pt]"
        lines.append(alpha_row)
        lines.append(beta_row)

    lines.append(r"\bottomrule")
    lines.append(r"\end{tabular}")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    print("Fetching FF5 daily data...")
    ff5 = fetch_ff5_daily()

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
        ls = factor_ls_daily(fp_f, price_wide, trading_days)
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
            ls = factor_ls_daily(fp_f, price_wide, trading_days)
            results[factor][name] = run_ff5(ls, ff5)

    print("Processing GRPO-TTC...")
    grpo_ttc_all = load_model_data(
        ("GRPO-TTC", "grpo_inf_ttc_overwrite.csv", True, False), TEST_START, TEST_END)
    for factor in factors:
        fp_f = grpo_ttc_all[grpo_ttc_all["parent"] == factor].copy() if not grpo_ttc_all.empty else pd.DataFrame()
        if fp_f.empty:
            results[factor]["GRPO-TTC"] = None; continue
        ls = factor_ls_daily(fp_f, price_wide, trading_days)
        results[factor]["GRPO-TTC"] = run_ff5(ls, ff5)

    # Print table
    print("\n" + "=" * 120)
    print("Table 15: FF5 Factor-Level L/S Alpha — Daily Rebalancing")
    print("=" * 120)
    hdr = f"{'Factor':<28}"
    for m in MODEL_ORDER:
        hdr += f"  {m:>20}"
    print(hdr)
    print("-" * 120)
    for factor in factors:
        fdisp = FACTOR_DISPLAY[factor]
        row = f"{fdisp:<28}"
        best_m = None
        best_a = -np.inf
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
    csv_path = OUTPUT_DIR_LOCAL / "table15_ff5_factor_ls_daily.csv"
    df_out.to_csv(csv_path, index=False)
    print(f"\nSaved: {csv_path}")

    # Build LaTeX and save
    latex = build_latex(results)
    tex_path = OUTPUT_DIR_LOCAL / "table15_ff5_factor_ls_daily.tex"
    tex_path.write_text(latex)
    print(f"LaTeX: {tex_path}")

    return results


if __name__ == "__main__":
    main()
