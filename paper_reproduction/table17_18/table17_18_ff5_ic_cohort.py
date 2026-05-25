"""
Tables 16 & 17 — FF5-adjusted annualised alpha (%) for IC-selected cohort portfolios.

Table 16 (tab:ff5_majority_daily)   — daily rebalancing   (Jan 2024–Jun 2025)
Table 17 (tab:ff5_majority_monthly) — monthly rebalancing (18 periods, Jan 2024–Jun 2025)

Two approaches shown, consistent with Tables 12 & 13 (IC-selected cohorts):
  One-step : IC top-3 subfactors per ticker (GPT train+val) → direct MV → filing label
  Two-step : IC top-3 parent factors per ticker (GPT train+val) → all subfactors within
             those parents → MV within parent → MV across parents → filing label

L/S   : actual Pos-minus-Neg spread series (one time series, not combined variance).
FF5   : downloaded live from Ken French data library.
HAC SEs: lag=21 (daily), lag=1 (monthly). RF=0 for L/S; RF subtracted for cohorts.

IC caches: table12_13/output/ic_weights_top3.csv
           table12_13/output/ic_weights_top3_parents.csv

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
    majority_vote,
    EXTRACT_DIR as EXTRACT_DIR_BASE,
)

OUTPUT_DIR = _HERE / "output"
OUTPUT_DIR.mkdir(exist_ok=True)

EXTRACT_DIR = Path(EXTRACT_DIR_BASE)

IC_TOPK_CACHE = _REPRODUCE_ROOT / "table12_13" / "output" / "ic_weights_top3.csv"
IC_TOP_PARENTS_CACHE = _REPRODUCE_ROOT / "table12_13" / "output" / "ic_weights_top3_parents.csv"

ORDINAL = {"very_negative": -2, "negative": -1, "neutral": 0,
           "positive": 1, "very_positive": 2}

TEST_START_D = "2024-01-01"
TEST_END_D   = "2025-06-30"
TEST_START_M = "2024-01-01"
TEST_END_M   = "2025-07-31"

MIN_OBS_D = 30
MIN_OBS_M = 8
LAG_D     = 21
LAG_M     = 1

MODEL_ORDER  = ["LM", "GPT Teacher", "SFT", "DPO", "GRPO", "SFT-TTC", "DPO-TTC", "GRPO-TTC"]
MODEL_LATEX  = {
    "LM":          "LM",
    "GPT Teacher": "GPT",
    "SFT":         "SFT",
    "DPO":         "DPO",
    "GRPO":        "GRPO",
    "SFT-TTC":     r"SFT$_\text{TTC}$",
    "DPO-TTC":     r"DPO$_\text{TTC}$",
    "GRPO-TTC":    r"GRPO$_\text{TTC}$",
}
COHORTS = ["Neg", "Neu", "Pos", "L/S"]

_COARSE_TO_FINE = {"Neg": "negative", "Neu": "neutral", "Pos": "positive"}


# ---------------------------------------------------------------------------
# FF5 data fetchers
# ---------------------------------------------------------------------------

def fetch_ff5_daily() -> pd.DataFrame:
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
                     names=["Date", "Mkt-RF", "SMB", "HML", "RMW", "CMA", "RF"])
    df["Date"] = pd.to_datetime(df["Date"].astype(str), format="%Y%m%d")
    return df.set_index("Date").apply(pd.to_numeric, errors="coerce") / 100


def fetch_ff5_monthly() -> pd.DataFrame:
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
                     names=["Date", "Mkt-RF", "SMB", "HML", "RMW", "CMA", "RF"])
    df["Date"] = pd.to_datetime(df["Date"].astype(str).str.strip(), format="%Y%m")
    return df.set_index("Date").apply(pd.to_numeric, errors="coerce") / 100


# ---------------------------------------------------------------------------
# LM signal loading — returns subfactor-level rows (no MV applied)
# ---------------------------------------------------------------------------

def load_lm_signals(extract_dir: Path, test_start: str) -> pd.DataFrame:
    """Load TASK13 audit JSONs, score with LM dict. Returns subfactor-level rows."""
    try:
        import pysentiment2 as ps
        lm = ps.LM()
    except ImportError:
        raise ImportError("pip install pysentiment2")

    rows = []
    for tdir in sorted(extract_dir.iterdir()):
        if not tdir.is_dir():
            continue
        ticker = tdir.name
        for jf in tdir.glob("*_TASK13_AUDIT.json"):
            parts = jf.name.split("_")
            try:
                m, d, y = parts[1].split("-")
                filing_date = pd.Timestamp(f"{y}-{m}-{d}")
            except Exception:
                continue
            if filing_date < pd.Timestamp(test_start):
                continue
            try:
                data = json.loads(jf.read_text(encoding="utf-8"))
            except Exception:
                continue
            for fa in data.get("factor_audits", []):
                factor = fa.get("factor", "")
                if not factor:
                    continue
                eu_list = fa.get("evidence_used") or []
                quotes = ([eu.get("original_quote", "").strip() for eu in eu_list
                           if isinstance(eu, dict)] if isinstance(eu_list, list)
                          else ([eu_list.strip()] if isinstance(eu_list, str) else []))
                quotes = [q for q in quotes if q]
                if not quotes:
                    continue
                pol = lm.get_score(lm.tokenize(" ".join(quotes))).get("Polarity", 0)
                label = "positive" if pol > 0 else ("negative" if pol < 0 else "neutral")
                rows.append({"Date": filing_date, "Symbol": ticker,
                             "parent": factor.split(".")[0], "factor": factor,
                             "label": label, "score": pol})

    if not rows:
        return pd.DataFrame(columns=["Date", "Symbol", "parent", "factor", "label", "score"])
    df = pd.DataFrame(rows)
    df["Date"] = pd.to_datetime(df["Date"])
    return df


# ---------------------------------------------------------------------------
# IC-based filter and aggregation functions (consistent with Tables 12 & 13)
# ---------------------------------------------------------------------------

def apply_ic_filter_topk(fp: pd.DataFrame, topk_weights: pd.DataFrame) -> pd.DataFrame:
    """Keep only the top-K IC-selected subfactors per ticker."""
    mw = topk_weights[topk_weights["model"] == "GPT Teacher"]
    if mw.empty:
        return fp
    keep = set(zip(mw["ticker"], mw["factor"]))
    mask = fp.apply(lambda r: (r["Symbol"], r["factor"]) in keep, axis=1)
    filtered = fp[mask].copy()
    return filtered if not filtered.empty else fp


def apply_ic_filter_top_parents(fp: pd.DataFrame, top_parents: pd.DataFrame) -> pd.DataFrame:
    """Keep all subfactors belonging to the top-K IC-selected parent factors per ticker."""
    mw = top_parents[top_parents["model"] == "GPT Teacher"]
    if mw.empty:
        return fp
    keep = set(zip(mw["ticker"], mw["parent"]))
    mask = fp.apply(lambda r: (r["Symbol"], r["parent"]) in keep, axis=1)
    filtered = fp[mask].copy()
    return filtered if not filtered.empty else fp


def build_mv_fp(fp: pd.DataFrame) -> pd.DataFrame:
    """One-step: direct majority vote across selected subfactors → filing label."""
    coarse_map = {"very_negative": "Neg", "negative": "Neg", "neutral": "Neu",
                  "positive": "Pos", "very_positive": "Pos"}
    to_fine    = {"Neg": "negative", "Neu": "neutral", "Pos": "positive"}
    records = []
    for (date, sym), grp in fp.groupby(["Date", "Symbol"]):
        valid = grp[grp["label"].isin(coarse_map)]
        if valid.empty:
            continue
        cl = valid["label"].map(coarse_map)
        n_pos, n_neg = (cl == "Pos").sum(), (cl == "Neg").sum()
        mv = "Pos" if n_pos > n_neg else ("Neg" if n_neg > n_pos else "Neu")
        sc = grp["score"].mean() if "score" in grp.columns else 0.0
        records.append({"Date": date, "Symbol": sym,
                        "parent": "ic_mv", "factor": "ic_mv",
                        "label": to_fine[mv], "score": sc})
    if not records:
        return pd.DataFrame(columns=["Date", "Symbol", "parent", "factor", "label", "score"])
    df = pd.DataFrame(records)
    df["Date"] = pd.to_datetime(df["Date"])
    return df


def build_twostep_mv(fp: pd.DataFrame) -> pd.DataFrame:
    """Two-step: MV within each parent → MV across parents → filing label."""
    coarse_map = {"very_negative": "Neg", "negative": "Neg", "neutral": "Neu",
                  "positive": "Pos", "very_positive": "Pos"}
    to_fine    = {"Neg": "negative", "Neu": "neutral", "Pos": "positive"}
    records = []
    for (date, sym), grp in fp.groupby(["Date", "Symbol"]):
        valid = grp[grp["label"].isin(coarse_map)].copy()
        if valid.empty:
            continue
        valid["coarse"] = valid["label"].map(coarse_map)
        parent_labels = []
        for parent, pgrp in valid.groupby("parent"):
            n_pos = (pgrp["coarse"] == "Pos").sum()
            n_neg = (pgrp["coarse"] == "Neg").sum()
            parent_labels.append("Pos" if n_pos > n_neg else ("Neg" if n_neg > n_pos else "Neu"))
        n_pos = parent_labels.count("Pos")
        n_neg = parent_labels.count("Neg")
        mv = "Pos" if n_pos > n_neg else ("Neg" if n_neg > n_pos else "Neu")
        sc = grp["score"].mean() if "score" in grp.columns else 0.0
        records.append({"Date": date, "Symbol": sym,
                        "parent": "ic_twostep", "factor": "ic_twostep",
                        "label": to_fine[mv], "score": sc})
    if not records:
        return pd.DataFrame(columns=["Date", "Symbol", "parent", "factor", "label", "score"])
    df = pd.DataFrame(records)
    df["Date"] = pd.to_datetime(df["Date"])
    return df


# ---------------------------------------------------------------------------
# Cohort return series
# ---------------------------------------------------------------------------

def daily_cohort_returns(cp, price_wide, test_start, test_end):
    start_dt, end_dt = pd.Timestamp(test_start), pd.Timestamp(test_end)
    ret   = price_wide.loc[start_dt:end_dt].pct_change().iloc[1:]
    cp_al = cp.reindex(ret.index)
    out   = {c: {} for c in ["Neg", "Neu", "Pos"]}
    for date in ret.index:
        avail = ret.loc[date].dropna().index
        for coh in out:
            tickers = [t for t in cp_al.columns
                       if cp_al.loc[date, t] == coh and t in avail]
            if tickers:
                out[coh][date] = ret.loc[date, tickers].mean()
    return {c: pd.Series(v, name=c) for c, v in out.items()}


def monthly_cohort_returns(cp, price_wide, trading_days, test_start, test_end):
    ftds = first_trading_days(trading_days, test_start, test_end)
    out  = {c: {} for c in ["Neg", "Neu", "Pos"]}
    for i in range(len(ftds) - 1):
        entry, exit_ = ftds[i], ftds[i + 1]
        if entry not in cp.index:
            continue
        price_sub = price_wide.loc[entry:exit_]
        if len(price_sub) < 2:
            continue
        period_ret = (price_sub.iloc[-1] / price_sub.iloc[0]) - 1.0
        for coh in out:
            mask = cp.loc[entry] == coh
            tickers = [t for t in mask[mask].index
                       if t in period_ret.index and not np.isnan(period_ret[t])]
            if tickers:
                out[coh][entry] = period_ret[tickers].mean()
    return {c: pd.Series(v, name=c) for c, v in out.items()}


# ---------------------------------------------------------------------------
# FF5 regression helpers
# ---------------------------------------------------------------------------

def run_ff5(ret_series: pd.Series, ff5: pd.DataFrame, lag: int,
            subtract_rf: bool = True, min_obs: int = 10) -> dict:
    # Monthly portfolio returns are indexed at first-trading-days; FF5 monthly at
    # month-start. The join naturally excludes January entries (first trading day
    # ≠ Jan 1), matching the paper's computation.
    df = pd.DataFrame({"ret": ret_series}).join(ff5, how="inner").dropna()
    if len(df) < min_obs:
        return dict(alpha=np.nan, t=np.nan, p=np.nan, b_mkt=np.nan, n=len(df))
    y = df["ret"] - df["RF"] if subtract_rf else df["ret"]
    X = sm.add_constant(df[["Mkt-RF", "SMB", "HML", "RMW", "CMA"]])
    try:
        res = sm.OLS(y, X).fit(cov_type="HAC", cov_kwds={"maxlags": lag})
    except Exception:
        return dict(alpha=np.nan, t=np.nan, p=np.nan, b_mkt=np.nan, n=len(df))
    ann = 252 if lag == LAG_D else 12
    return dict(
        alpha = res.params["const"] * ann * 100,
        t     = res.tvalues["const"],
        p     = res.pvalues["const"],
        b_mkt = res.params["Mkt-RF"],
        n     = len(df),
    )


def sig_star(p):
    if np.isnan(p): return ""
    if p < 0.001: return "***"
    if p < 0.01:  return "**"
    if p < 0.05:  return "*"
    if p < 0.10:  return "~"
    return ""


def fmt(r, key="alpha"):
    v = r.get(key, np.nan)
    if np.isnan(v): return "---"
    sign = "+" if v >= 0 else ""
    if key == "alpha":
        return f"{sign}{v:.0f}{sig_star(r.get('p', np.nan))}"
    if key == "t":
        return f"[{sign}{v:.2f}]"
    if key == "b_mkt":
        return f"{sign}{v:.2f}"
    return f"{sign}{v:.2f}"


# ---------------------------------------------------------------------------
# Process one model → daily & monthly result dicts
# ---------------------------------------------------------------------------

def process_model(mv_fp, price_wide, trading_days, ff5_d, ff5_m):
    results_d = {}
    results_m = {}

    # --- Daily ---
    cp_d, _ = forward_fill_v2(mv_fp, trading_days, delay=1,
                               test_start=TEST_START_D, test_end=TEST_END_D)
    coh_d = daily_cohort_returns(cp_d, price_wide, TEST_START_D, TEST_END_D)
    for coh in ["Neg", "Neu", "Pos"]:
        results_d[coh] = run_ff5(coh_d[coh], ff5_d, lag=LAG_D,
                                 subtract_rf=True, min_obs=MIN_OBS_D)
    # L/S: actual Pos-Neg spread series (one time series)
    shared_idx = coh_d["Pos"].index.intersection(coh_d["Neg"].index)
    ls_d = coh_d["Pos"].loc[shared_idx] - coh_d["Neg"].loc[shared_idx]
    results_d["L/S"] = run_ff5(ls_d, ff5_d, lag=LAG_D,
                                subtract_rf=False, min_obs=MIN_OBS_D)

    # --- Monthly ---
    cp_m, _ = forward_fill_v2(mv_fp, trading_days, delay=1,
                               test_start=TEST_START_M, test_end=TEST_END_M)
    coh_m = monthly_cohort_returns(cp_m, price_wide, trading_days,
                                   TEST_START_M, TEST_END_M)
    for coh in ["Neg", "Neu", "Pos"]:
        results_m[coh] = run_ff5(coh_m[coh], ff5_m, lag=LAG_M,
                                  subtract_rf=True, min_obs=MIN_OBS_M)
    shared_idx_m = coh_m["Pos"].index.intersection(coh_m["Neg"].index)
    ls_m = coh_m["Pos"].loc[shared_idx_m] - coh_m["Neg"].loc[shared_idx_m]
    results_m["L/S"] = run_ff5(ls_m, ff5_m, lag=LAG_M,
                                subtract_rf=False, min_obs=MIN_OBS_M)

    return results_d, results_m


# ---------------------------------------------------------------------------
# Print helpers
# ---------------------------------------------------------------------------

def print_table(title, results_by_model, models):
    sep = "=" * (10 + 22 * len(models))
    print("\n" + sep)
    print(title)
    print(sep)
    hdr = f"{'Cohort':<8}"
    for m in models:
        hdr += f"  {m:>20}"
    print(hdr)
    print("-" * (10 + 22 * len(models)))
    for coh in COHORTS:
        row = f"{coh:<8}"
        for m in models:
            r = results_by_model.get(m, {}).get(coh, {})
            a = fmt(r, "alpha")
            t = fmt(r, "t")
            b = fmt(r, "b_mkt")
            row += f"  {a:>6} {t:>8} {b:>5}"
        print(row)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    print("Fetching FF5 daily data...")
    ff5_d = fetch_ff5_daily()
    print("Fetching FF5 monthly data...")
    ff5_m = fetch_ff5_monthly()

    print("Loading price panel...")
    price_wide, trading_days = load_price_panel(
        os.path.join(DATA_DIR, "daily_prices_2015_2026.csv"))

    if not IC_TOPK_CACHE.exists() or not IC_TOP_PARENTS_CACHE.exists():
        raise FileNotFoundError("IC caches not found. Run table12_ic_cohort_daily.py first.")
    ic_topk        = pd.read_csv(IC_TOPK_CACHE)
    ic_top_parents = pd.read_csv(IC_TOP_PARENTS_CACHE)
    print(f"IC top-3 subfactors: {ic_topk['ticker'].nunique()} tickers")
    print(f"IC top-3 parents:    {ic_top_parents['ticker'].nunique()} tickers")

    one_d, one_m = {}, {}   # one-step results
    two_d, two_m = {}, {}   # two-step results

    # --- LM baseline ---
    print("Loading LM signals (this may take a while)...")
    lm_fp = load_lm_signals(EXTRACT_DIR, TEST_START_D)
    print(f"  LM: {len(lm_fp)} subfactor rows")

    lm_1 = build_mv_fp(apply_ic_filter_topk(lm_fp, ic_topk))
    lm_2 = build_twostep_mv(apply_ic_filter_top_parents(lm_fp, ic_top_parents))
    one_d["LM"], one_m["LM"] = process_model(lm_1, price_wide, trading_days, ff5_d, ff5_m)
    two_d["LM"], two_m["LM"] = process_model(lm_2, price_wide, trading_days, ff5_d, ff5_m)

    # --- Learned models + GPT Teacher ---
    for spec in MODEL_SPECS:
        name = spec[0]
        print(f"Processing {name}...")
        fp_all = load_model_data(spec, TEST_START_D, TEST_END_M)
        if fp_all.empty:
            print("  No data")
            continue
        fp_1 = build_mv_fp(apply_ic_filter_topk(fp_all, ic_topk))
        fp_2 = build_twostep_mv(apply_ic_filter_top_parents(fp_all, ic_top_parents))
        one_d[name], one_m[name] = process_model(fp_1, price_wide, trading_days, ff5_d, ff5_m)
        two_d[name], two_m[name] = process_model(fp_2, price_wide, trading_days, ff5_d, ff5_m)

    # --- GRPO-TTC ---
    print("Processing GRPO-TTC...")
    grpo_ttc_fp = load_model_data(
        ("GRPO-TTC", "grpo_inf_ttc_overwrite.csv", True, False), TEST_START_D, TEST_END_M)
    if not grpo_ttc_fp.empty:
        gt_1 = build_mv_fp(apply_ic_filter_topk(grpo_ttc_fp, ic_topk))
        gt_2 = build_twostep_mv(apply_ic_filter_top_parents(grpo_ttc_fp, ic_top_parents))
        one_d["GRPO-TTC"], one_m["GRPO-TTC"] = process_model(gt_1, price_wide, trading_days, ff5_d, ff5_m)
        two_d["GRPO-TTC"], two_m["GRPO-TTC"] = process_model(gt_2, price_wide, trading_days, ff5_d, ff5_m)

    models = [m for m in MODEL_ORDER if m in one_d]

    print("\n=== TABLE 17 — IC-Selected FF5 Cohorts, DAILY ===")
    print_table("ONE-STEP (IC top-3 subfactors/ticker, direct MV)", one_d, models)
    print_table("TWO-STEP (IC top-3 parents/ticker, 2-step MV)",    two_d, models)
    print("\n=== TABLE 18 — IC-Selected FF5 Cohorts, MONTHLY ===")
    print_table("ONE-STEP (IC top-3 subfactors/ticker, direct MV)", one_m, models)
    print_table("TWO-STEP (IC top-3 parents/ticker, 2-step MV)",    two_m, models)

    # --- Save CSV ---
    rows = []
    for freq, step, results_by_model in [
        ("D", "1step", one_d), ("D", "2step", two_d),
        ("M", "1step", one_m), ("M", "2step", two_m),
    ]:
        for m in models:
            for coh in COHORTS:
                r = results_by_model.get(m, {}).get(coh, {})
                rows.append({
                    "freq": freq, "step": step, "model": m, "cohort": coh,
                    "alpha": r.get("alpha", np.nan),
                    "t":     r.get("t",     np.nan),
                    "p":     r.get("p",     np.nan),
                    "b_mkt": r.get("b_mkt", np.nan),
                    "n":     r.get("n",     0),
                })
    csv_path = OUTPUT_DIR / "table17_18_ff5_ic_cohort.csv"
    pd.DataFrame(rows).to_csv(csv_path, index=False)
    print(f"\nSaved: {csv_path}")

    return one_d, one_m, two_d, two_m


if __name__ == "__main__":
    main()
