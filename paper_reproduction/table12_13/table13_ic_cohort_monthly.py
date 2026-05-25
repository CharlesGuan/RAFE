"""
Table 11 (tab:cohort_ridge_monthly) — 3-cohort filing-level majority-vote
performance, restricted to Ridge-selected subfactors per ticker,
monthly rebalancing (24 periods, Jan 2024 – Jan 2026).

Same Ridge selection and majority-vote logic as Table 10 (daily).
Uses cached ridge_weights_all.csv from the Table 10 run.

Portfolio construction
----------------------
- Buy-and-hold between monthly rebalancing periods (same as Table 9).
- L/S Sharpe: actual Pos-Neg monthly spread series (RF=0), with IC and AvgN.

Sources
-------
GPT teacher   : data/Extract/ TASK13_AUDIT JSON files
Learned models: data/sft_inf.csv, dpo_inf.csv, grpo_inf.csv,
                sft_inf_ttc.csv, dpo_inf_ttc.csv
LM baseline   : TASK13_AUDIT evidence_used scored with pysentiment2 LM dict
Prices        : data/daily_prices_2015_2026.csv
Ridge cache   : output/ridge_weights_all.csv

Paper values (tab:cohort_ridge_monthly)
-----------------------------------------
GPT: Neg(-0.77,+1.04,-6.5,8.5,-17.4,+0.047,15.4) Neu(+0.34,+1.67,+2.3,6.8,-6.3,+0.076,12.2)
     Pos(+0.43,+1.41,+3.2,7.4,-13.7,-0.066,16.7) L/S(+0.79,+0.79,+9.7,12.2,-10.9)
SFT: Neg(-0.08,+0.98,-0.7,7.8,-12.7,+0.035,10.2) Neu(-2.56,+0.03,-17.5***,6.8,-14.3,+0.005,7.9)
     Pos(-0.09,+1.28,-0.8,9.5,-11.9,-0.015,20.3) L/S(+0.01,+0.01,+0.2,14.4,-10.3)
DPO: Neg(+0.08,+1.28,+0.8,10.1,-14.0,+0.096,9.3) Neu(-0.29,+0.05,-2.8,9.6,-17.5,+0.055,7.3)
     Pos(-0.31,+1.03,-2.0,6.3,-12.4,+0.035,20.5) L/S(-0.81,-0.81,-13.0,16.1,-19.0)
GRPO: Neg(+0.10,+0.74,+0.9,9.1,-12.2,-0.081,9.1) Neu(-0.11,+0.99,-1.1,10.4,-11.8,-0.116,7.9)
      Pos(-0.94,+1.17,-6.1,6.6,-14.0,-0.016,22.0) L/S(+0.26,+0.26,+4.3,16.8,-4.9)
SFT-TTC: Neg(-1.11,+0.65,-11.3,10.2,-23.3,+0.035,9.1) Neu(-1.13,+1.50,-12.5*,11.1,-11.9,+0.044,5.3)
          Pos(-0.02,+1.35,-0.1,7.2,-10.8,+0.000,23.4) L/S(+0.58,+0.58,+8.5,14.6,-6.3)
DPO-TTC: Neg(+1.25,+1.07,+7.1*,5.7,-8.6,+0.029,11.5) Neu(-1.78,+0.58,-16.6***,9.3,-19.6,+0.010,5.2)
          Pos(-0.65,+1.17,-5.4,8.3,-15.7,+0.042,21.0) L/S(-0.19,-0.19,-1.9,10.1,-9.3)

Verified: 2026-05-18
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

_HERE = Path(__file__).resolve().parent
_REPRODUCE_ROOT = _HERE.parent  # parent of this script's folder == repro root
sys.path.insert(0, str(_REPRODUCE_ROOT))
from utils import (
    DATA_DIR, MODEL_SPECS,
    load_model_data, load_price_panel,
    forward_fill_v2, run_monthly, first_trading_days,
    newey_west_tstat,
    EXTRACT_DIR as EXTRACT_DIR_BASE,
)

OUTPUT_DIR_LOCAL = _HERE / "output"
OUTPUT_DIR_LOCAL.mkdir(exist_ok=True)

IC_TOPK_CACHE        = OUTPUT_DIR_LOCAL / "ic_weights_top3.csv"
IC_TOP_PARENTS_CACHE = OUTPUT_DIR_LOCAL / "ic_weights_top3_parents.csv"

TEST_START = "2024-01-01"
TEST_END   = "2025-07-31"
ANN        = 12.0

EXTRACT_DIR = Path(EXTRACT_DIR_BASE)

PAPER = {
    "GPT Teacher": {
        "Neg": (-0.77, +1.04, -6.5,  8.5, -17.4, +0.047, 15.4),
        "Neu": (+0.34, +1.67, +2.3,  6.8,  -6.3, +0.076, 12.2),
        "Pos": (+0.43, +1.41, +3.2,  7.4, -13.7, -0.066, 16.7),
        "L/S": (+0.79, +0.79, +9.7, 12.2, -10.9, None, None),
    },
    "SFT": {
        "Neg": (-0.08, +0.98,  -0.7,  7.8, -12.7, +0.035, 10.2),
        "Neu": (-2.56, +0.03, -17.5,  6.8, -14.3, +0.005,  7.9),
        "Pos": (-0.09, +1.28,  -0.8,  9.5, -11.9, -0.015, 20.3),
        "L/S": (+0.01, +0.01,  +0.2, 14.4, -10.3, None, None),
    },
    "DPO": {
        "Neg": (+0.08, +1.28, +0.8, 10.1, -14.0, +0.096,  9.3),
        "Neu": (-0.29, +0.05, -2.8,  9.6, -17.5, +0.055,  7.3),
        "Pos": (-0.31, +1.03, -2.0,  6.3, -12.4, +0.035, 20.5),
        "L/S": (-0.81, -0.81, -13.0, 16.1, -19.0, None, None),
    },
    "GRPO": {
        "Neg": (+0.10, +0.74, +0.9,  9.1, -12.2, -0.081,  9.1),
        "Neu": (-0.11, +0.99, -1.1, 10.4, -11.8, -0.116,  7.9),
        "Pos": (-0.94, +1.17, -6.1,  6.6, -14.0, -0.016, 22.0),
        "L/S": (+0.26, +0.26, +4.3, 16.8,  -4.9, None, None),
    },
    "SFT-TTC": {
        "Neg": (-1.11, +0.65, -11.3, 10.2, -23.3, +0.035,  9.1),
        "Neu": (-1.13, +1.50, -12.5, 11.1, -11.9, +0.044,  5.3),
        "Pos": (-0.02, +1.35,  -0.1,  7.2, -10.8, +0.000, 23.4),
        "L/S": (+0.58, +0.58,  +8.5, 14.6,  -6.3, None, None),
    },
    "DPO-TTC": {
        "Neg": (+1.25, +1.07, +7.1,  5.7,  -8.6, +0.029, 11.5),
        "Neu": (-1.78, +0.58, -16.6,  9.3, -19.6, +0.010,  5.2),
        "Pos": (-0.65, +1.17, -5.4,  8.3, -15.7, +0.042, 21.0),
        "L/S": (-0.19, -0.19, -1.9, 10.1,  -9.3, None, None),
    },
}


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
                           if isinstance(eu,dict)] if isinstance(eu_list,list) else
                          ([eu_list.strip()] if isinstance(eu_list,str) else []))
                quotes = [q for q in quotes if q]
                if not quotes: continue
                pol   = lm.get_score(lm.tokenize(" ".join(quotes))).get("Polarity", 0)
                label = "positive" if pol>0 else ("negative" if pol<0 else "neutral")
                rows.append({"Date":filing_date,"Symbol":ticker,"parent":factor.split(".")[0],
                             "factor":factor,"label":label,"score":pol})
    if not rows:
        return pd.DataFrame(columns=["Date","Symbol","parent","factor","label","score"])
    df = pd.DataFrame(rows); df["Date"] = pd.to_datetime(df["Date"]); return df


# ---------------------------------------------------------------------------
# Ridge filter + majority vote
# ---------------------------------------------------------------------------

def apply_ic_filter_topk(fp: pd.DataFrame, topk_weights: pd.DataFrame) -> pd.DataFrame:
    """Keep only the top-K IC-selected subfactors per ticker."""
    mw = topk_weights[topk_weights["model"] == "GPT Teacher"]
    if mw.empty: return fp
    keep = set(zip(mw["ticker"], mw["factor"]))
    mask = fp.apply(lambda r: (r["Symbol"], r["factor"]) in keep, axis=1)
    filtered = fp[mask].copy()
    return filtered if not filtered.empty else fp


def apply_ic_filter_top_parents(fp: pd.DataFrame, top_parents: pd.DataFrame) -> pd.DataFrame:
    """Keep all subfactors belonging to the top-K IC-selected parent factors per ticker."""
    mw = top_parents[top_parents["model"] == "GPT Teacher"]
    if mw.empty: return fp
    keep = set(zip(mw["ticker"], mw["parent"]))
    mask = fp.apply(lambda r: (r["Symbol"], r["parent"]) in keep, axis=1)
    filtered = fp[mask].copy()
    return filtered if not filtered.empty else fp


def build_twostep_mv(fp: pd.DataFrame) -> pd.DataFrame:
    """Two-step majority vote: subfactors→parent factor→filing label."""
    coarse_map = {"very_negative":"Neg","negative":"Neg","neutral":"Neu",
                  "positive":"Pos","very_positive":"Pos"}
    to_fine    = {"Neg":"negative","Neu":"neutral","Pos":"positive"}
    records = []
    for (date, sym), grp in fp.groupby(["Date","Symbol"]):
        valid = grp[grp["label"].isin(coarse_map)].copy()
        if valid.empty: continue
        valid["coarse"] = valid["label"].map(coarse_map)
        parent_labels = []
        for parent, pgrp in valid.groupby("parent"):
            n_pos = (pgrp["coarse"]=="Pos").sum()
            n_neg = (pgrp["coarse"]=="Neg").sum()
            parent_labels.append("Pos" if n_pos>n_neg else ("Neg" if n_neg>n_pos else "Neu"))
        n_pos = parent_labels.count("Pos"); n_neg = parent_labels.count("Neg")
        mv = "Pos" if n_pos>n_neg else ("Neg" if n_neg>n_pos else "Neu")
        sc = grp["score"].mean() if "score" in grp.columns else 0.0
        records.append({"Date":date,"Symbol":sym,"parent":"ic_twostep","factor":"ic_twostep",
                        "label":to_fine[mv],"score":sc})
    if not records:
        return pd.DataFrame(columns=["Date","Symbol","parent","factor","label","score"])
    df = pd.DataFrame(records); df["Date"] = pd.to_datetime(df["Date"]); return df


def build_mv_fp(fp: pd.DataFrame) -> pd.DataFrame:
    coarse_map = {"very_negative":"Neg","negative":"Neg","neutral":"Neu",
                  "positive":"Pos","very_positive":"Pos"}
    to_fine = {"Neg":"negative","Neu":"neutral","Pos":"positive"}
    records = []
    for (date,sym), grp in fp.groupby(["Date","Symbol"]):
        valid = grp[grp["label"].isin(coarse_map)]
        if valid.empty: continue
        cl = valid["label"].map(coarse_map)
        n_pos,n_neg = (cl=="Pos").sum(),(cl=="Neg").sum()
        mv = "Pos" if n_pos>n_neg else ("Neg" if n_neg>n_pos else "Neu")
        sc = grp["score"].mean() if "score" in grp.columns else 0.0
        records.append({"Date":date,"Symbol":sym,"parent":"ic_mv","factor":"ic_mv",
                        "label":to_fine[mv],"score":sc})
    if not records:
        return pd.DataFrame(columns=["Date","Symbol","parent","factor","label","score"])
    df = pd.DataFrame(records); df["Date"] = pd.to_datetime(df["Date"]); return df


# ---------------------------------------------------------------------------
# Monthly L/S with IC and AvgN
# ---------------------------------------------------------------------------

def compute_ls_monthly(cp, sp, price_wide, trading_days):
    ftds = first_trading_days(trading_days, TEST_START, TEST_END)
    if len(ftds) < 2:
        return {k: np.nan for k in ["IR","Sharpe","Exc","Vol","MDD","IC","pval","avg_n"]}

    spread_list, sc_list, fv_list, n_list = [], [], [], []
    for i in range(len(ftds) - 1):
        entry_day = ftds[i]; exit_day = ftds[i+1]
        if entry_day not in cp.index: continue
        price_sub = price_wide.loc[entry_day:exit_day]
        if len(price_sub) < 2: continue
        period_ret = (price_sub.iloc[-1] / price_sub.iloc[0]) - 1.0
        avail = period_ret.dropna().index
        cohort_row = cp.loc[entry_day]
        score_row  = sp.loc[entry_day] if entry_day in sp.index else pd.Series(dtype=float)
        pos_t = [t for t in cohort_row[cohort_row=="Pos"].index if t in avail]
        neg_t = [t for t in cohort_row[cohort_row=="Neg"].index if t in avail]
        if not pos_t or not neg_t: continue
        spread_list.append(period_ret[pos_t].mean() - period_ret[neg_t].mean())
        n_list.append(len(pos_t) + len(neg_t))
        # IC
        if i + 1 < len(ftds) - 1:
            ne, nx = ftds[i+1], ftds[i+2]
            pn = price_wide.loc[ne:nx]
            fwd = ((pn.iloc[-1]/pn.iloc[0])-1.0) if len(pn)>=2 else pd.Series(np.nan, index=period_ret.index)
        else:
            fwd = pd.Series(np.nan, index=period_ret.index)
        all_t = pos_t + neg_t
        sv = score_row.reindex(all_t).values.astype(float) if len(score_row)>0 else np.full(len(all_t),np.nan)
        sc_list.extend(sv.tolist()); fv_list.extend(fwd.reindex(all_t).values.astype(float).tolist())

    if len(spread_list) < 2:
        return {k: np.nan for k in ["IR","Sharpe","Exc","Vol","MDD","IC","pval","avg_n"]}
    spread = np.array(spread_list)
    ls_std = spread.std(ddof=1)
    ls_sharpe = spread.mean()/ls_std*np.sqrt(ANN) if ls_std>0 else np.nan
    ann_exc = spread.mean()*ANN*100; ls_vol = ls_std*np.sqrt(ANN)*100
    cum_s = np.cumprod(1+spread); peak_s = np.maximum.accumulate(cum_s)
    ls_mdd = ((cum_s-peak_s)/peak_s).min()*100
    _, pval = newey_west_tstat(spread, lag=1)
    sc_arr=np.array(sc_list); fv_arr=np.array(fv_list)
    mask = ~(np.isnan(sc_arr)|np.isnan(fv_arr))
    ic,_ = stats.spearmanr(sc_arr[mask],fv_arr[mask]) if mask.sum()>=5 else (np.nan,np.nan)
    avg_n = np.mean(n_list) if n_list else np.nan
    return {"IR":round(ls_sharpe,2),"Sharpe":round(ls_sharpe,2),
            "Exc":round(ann_exc,1),"Vol":round(ls_vol,1),"MDD":round(ls_mdd,1),
            "IC":round(ic,3) if not np.isnan(ic) else np.nan,
            "pval":round(pval,4) if not np.isnan(pval) else np.nan,
            "avg_n":round(avg_n,1) if not np.isnan(avg_n) else np.nan}


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    print("Loading price panel...")
    price_wide, trading_days = load_price_panel(
        os.path.join(DATA_DIR, "daily_prices_2015_2026.csv"))

    if not IC_TOPK_CACHE.exists():
        raise FileNotFoundError(f"IC top-K cache not found: {IC_TOPK_CACHE}\n"
                                "Run table10_ridge_cohort_daily.py first.")
    print(f"Loading IC top-K weights from {IC_TOPK_CACHE}")
    ic_topk = pd.read_csv(IC_TOPK_CACHE)

    if not IC_TOP_PARENTS_CACHE.exists():
        raise FileNotFoundError(f"IC top-parents cache not found: {IC_TOP_PARENTS_CACHE}\n"
                                "Run table10_ridge_cohort_daily.py first.")
    print(f"Loading IC top-parents weights from {IC_TOP_PARENTS_CACHE}")
    ic_top_parents = pd.read_csv(IC_TOP_PARENTS_CACHE)

    print("Loading LM signals...")
    lm_fp = load_lm_signals(EXTRACT_DIR)

    model_order = ["LM", "GPT Teacher", "SFT", "DPO", "GRPO", "SFT-TTC", "DPO-TTC", "GRPO-TTC"]
    res_1step, res_2step = {}, {}

    def _cohorts(mv_fp):
        cp, sp = forward_fill_v2(mv_fp, trading_days, delay=1,
                                 test_start=TEST_START, test_end=TEST_END)
        res = run_monthly(cp, sp, price_wide, trading_days, TEST_START, TEST_END)
        for coh in ["Neg","Neu","Pos"]:
            if coh in res and not pd.isna(res[coh].get("MDD", np.nan)):
                res[coh]["MDD"] = -abs(res[coh]["MDD"])
        res["L/S"] = compute_ls_monthly(cp, sp, price_wide, trading_days)
        return res

    for spec in MODEL_SPECS:
        name = spec[0]
        print(f"Processing {name}...")
        fp = load_model_data(spec, TEST_START, TEST_END)
        # One-step: top-K subfactors per ticker → direct majority vote
        fp_1 = apply_ic_filter_topk(fp, ic_topk)
        res_1step[name] = _cohorts(build_mv_fp(fp_1))
        # Two-step: top-K parents per ticker → all subfactors within → vote within parent → vote across
        fp_2 = apply_ic_filter_top_parents(fp, ic_top_parents)
        res_2step[name] = _cohorts(build_twostep_mv(fp_2))

    print("Processing LM...")
    lm_1 = apply_ic_filter_topk(lm_fp, ic_topk)
    res_1step["LM"] = _cohorts(build_mv_fp(lm_1))
    lm_2 = apply_ic_filter_top_parents(lm_fp, ic_top_parents)
    res_2step["LM"] = _cohorts(build_twostep_mv(lm_2))

    # GRPO-TTC: partial run (117 rows). IC top-3 subfactor filter retains 13 rows
    # (12 Pos, 1 Neg, 0 Neu) → one-step Neu empty, L/S dominated by noise.
    # IC top-3 parent filter retains 41 rows across 26 tickers → stable two-step.
    # IC undefined (near-binary ±1/0 scores → constant score arrays → Spearman NaN).
    print("Processing GRPO-TTC...")
    grpo_ttc_fp = load_model_data(
        ("GRPO-TTC", "grpo_inf_ttc_overwrite.csv", True, False), TEST_START, TEST_END)
    fp_1 = apply_ic_filter_topk(grpo_ttc_fp, ic_topk)
    res_1step["GRPO-TTC"] = _cohorts(build_mv_fp(fp_1))
    fp_2 = apply_ic_filter_top_parents(grpo_ttc_fp, ic_top_parents)
    res_2step["GRPO-TTC"] = _cohorts(build_twostep_mv(fp_2))

    cohort_order = ["Neg","Neu","Pos","L/S"]
    W = 160
    def _f(v, fmt="+.2f"): return f"{v:{fmt}}" if not pd.isna(v) else "---"

    print(); print("=" * W)
    print("TABLE 11 — IC-Selected, Monthly Rebalancing (Jan 2024–Jun 2025)")
    print(f"  {'Model':<12} {'Cohort':<6} "
          f"{'--- ONE-STEP (IC top-3 subfactors/ticker, direct MV) ---':^55}  "
          f"{'--- TWO-STEP (IC top-3 parents/ticker, all-subfactor 2-step MV) ---':^55}  "
          f"{'ΔShr':>6}")
    print(f"  {'':12} {'':6} "
          f"{'IR':>6} {'Shr':>6} {'Exc%':>7} {'Vol%':>6} {'MDD%':>7} {'IC':>7} {'AvgN':>5}  "
          f"{'IR':>6} {'Shr':>6} {'Exc%':>7} {'Vol%':>6} {'MDD%':>7} {'IC':>7} {'AvgN':>5}  "
          f"{'ΔShr':>6}")
    print("-" * W)

    rows_out = []
    for model in model_order:
        r1 = res_1step.get(model, {})
        r2 = res_2step.get(model, {})
        for coh in cohort_order:
            m1, m2 = r1.get(coh, {}), r2.get(coh, {})
            def g(m, k): return m.get(k, np.nan) if m else np.nan
            ir1,sh1,ex1,vo1,md1,ic1,an1 = (g(m1,"IR"),g(m1,"Sharpe"),g(m1,"Exc"),
                                             g(m1,"Vol"),g(m1,"MDD"),g(m1,"IC"),g(m1,"avg_n"))
            ir2,sh2,ex2,vo2,md2,ic2,an2 = (g(m2,"IR"),g(m2,"Sharpe"),g(m2,"Exc"),
                                             g(m2,"Vol"),g(m2,"MDD"),g(m2,"IC"),g(m2,"avg_n"))
            d_sh = sh2-sh1 if not (pd.isna(sh1) or pd.isna(sh2)) else np.nan
            print(f"  {model:<12} {coh:<6} "
                  f"{_f(ir1):>6} {_f(sh1):>6} {_f(ex1,'+.1f'):>7} "
                  f"{f'{vo1:.1f}' if not pd.isna(vo1) else '---':>6} "
                  f"{_f(md1,'+.1f'):>7} {_f(ic1):>7} "
                  f"{f'{an1:.1f}' if not pd.isna(an1) else '---':>5}  "
                  f"{_f(ir2):>6} {_f(sh2):>6} {_f(ex2,'+.1f'):>7} "
                  f"{f'{vo2:.1f}' if not pd.isna(vo2) else '---':>6} "
                  f"{_f(md2,'+.1f'):>7} {_f(ic2):>7} "
                  f"{f'{an2:.1f}' if not pd.isna(an2) else '---':>5}  "
                  f"{_f(d_sh):>6}")
            rows_out.append({"Model":model,"Cohort":coh,
                "1step_IR":round(ir1,2) if not pd.isna(ir1) else np.nan,
                "1step_Sharpe":round(sh1,2) if not pd.isna(sh1) else np.nan,
                "1step_Exc":round(ex1,1) if not pd.isna(ex1) else np.nan,
                "1step_Vol":round(vo1,1) if not pd.isna(vo1) else np.nan,
                "1step_MDD":round(md1,1) if not pd.isna(md1) else np.nan,
                "1step_IC":round(ic1,3) if not pd.isna(ic1) else np.nan,
                "1step_AvgN":round(an1,1) if not pd.isna(an1) else np.nan,
                "2step_IR":round(ir2,2) if not pd.isna(ir2) else np.nan,
                "2step_Sharpe":round(sh2,2) if not pd.isna(sh2) else np.nan,
                "2step_Exc":round(ex2,1) if not pd.isna(ex2) else np.nan,
                "2step_Vol":round(vo2,1) if not pd.isna(vo2) else np.nan,
                "2step_MDD":round(md2,1) if not pd.isna(md2) else np.nan,
                "2step_IC":round(ic2,3) if not pd.isna(ic2) else np.nan,
                "2step_AvgN":round(an2,1) if not pd.isna(an2) else np.nan,
                "delta_Sharpe":round(d_sh,2) if not pd.isna(d_sh) else np.nan})
        print("-" * W)
    print("=" * W)

    out_path = OUTPUT_DIR_LOCAL / "table11_ridge_cohort_monthly.csv"
    pd.DataFrame(rows_out).to_csv(out_path, index=False)
    print(f"\nSaved: {out_path}")


if __name__ == "__main__":
    main()
