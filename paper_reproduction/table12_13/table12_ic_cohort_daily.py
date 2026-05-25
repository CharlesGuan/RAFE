"""
Table 10 (tab:cohort_ridge) — 3-cohort filing-level majority-vote performance,
restricted to Ridge-selected subfactors per ticker, daily rebalancing (2024-2025).

Ridge selection
---------------
For each (ticker, model): pick the subfactor with the highest |Spearman
correlation| between its ordinal signal and next 21-day excess return over
the VALIDATION period (2023 for GPT Teacher from TASK13 audits; test period
2024+ used as proxy for learned models and LM since no 2023 inference files exist).

Majority vote
-------------
For each (Ticker, filing_date): after restricting to the Ridge-selected
subfactor, count Pos/Neg votes; majority wins; ties → Neu.

Portfolio construction
----------------------
- Signal forward-filled at t+1; equal-weight cohort; same benchmark/methodology
  as Table 8.
- L/S Sharpe: actual Pos-Neg spread series std (RF=0), with IC and AvgN.

Sources
-------
GPT teacher   : data/Extract/ TASK13_AUDIT JSON files
Learned models: data/sft_inf.csv, dpo_inf.csv, grpo_inf.csv,
                sft_inf_ttc.csv, dpo_inf_ttc.csv
LM baseline   : TASK13_AUDIT evidence_used scored with pysentiment2 LM dict
Prices        : data/daily_prices_2015_2026.csv
Ridge cache   : output/ridge_weights_all.csv (computed first run, then cached)

Paper values (tab:cohort_ridge)
---------------------------------
GPT: Neg(-0.42,+0.89,-3.7,8.9,-29.4,+0.024,15.4) Neu(-0.42,+0.91,-3.7,8.8,-22.9,+0.019,12.5)
     Pos(+0.13,+1.06,+1.0,7.4,-30.1,-0.007,16.8) L/S(+0.30,+0.30,+3.7,12.4,-18.6)
SFT: Neg(-0.74,+0.56,-6.9,9.3,-29.9,+0.054,10.3) Neu(-2.18,+0.51,-21.1***,9.7,-25.3,+0.022,7.8)
     Pos(+0.38,+0.99,+2.4,6.4,-25.9,-0.027,20.4) L/S(+0.27,+0.27,+10.5,38.6,-27.9)
DPO: Neg(-0.48,+0.93,-5.3,11.1,-31.1,+0.120,9.6) Neu(-0.60,-0.06,-6.3,10.6,-31.4,+0.063,7.4)
     Pos(-0.10,+0.87,-0.6,6.4,-25.2,+0.018,20.4) L/S(-0.11,-0.11,-4.1,38.6,-34.3)
GRPO: Neg(-0.38,+0.41,-4.3,11.3,-30.6,-0.075,9.3) Neu(-0.43,+0.70,-4.2,9.7,-26.1,-0.076,8.0)
      Pos(-0.70,+1.00,-4.3,6.1,-27.2,-0.027,22.0) L/S(+0.38,+0.38,+14.8,38.7,-27.5)
SFT-TTC: Neg(-1.16,+0.43,-14.9*,12.8,-37.3,+0.046,9.2) Neu(-1.08,+0.97,-12.7*,11.8,-30.6,+0.027,5.4)
          Pos(+0.11,+0.99,+0.7,6.4,-25.4,-0.020,23.5) L/S(+0.36,+0.36,+13.8,38.3,-26.4)
DPO-TTC: Neg(+0.28,+0.63,+2.2,7.8,-27.0,+0.014,11.8) Neu(-1.65,+0.44,-19.1**,11.6,-32.5,+0.019,5.2)
          Pos(-0.28,+1.01,-1.7,6.0,-27.9,+0.033,20.9) L/S(+0.21,+0.21,+8.4,39.0,-31.3)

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
    DATA_DIR, MODEL_SPECS, ORDINAL,
    load_model_data, load_price_panel,
    forward_fill_v2, run_daily,
    newey_west_tstat,
    EXTRACT_DIR as EXTRACT_DIR_BASE,
)

OUTPUT_DIR_LOCAL = _HERE / "output"
OUTPUT_DIR_LOCAL.mkdir(exist_ok=True)

IC_TOPK_CACHE         = OUTPUT_DIR_LOCAL / "ic_weights_top3.csv"
IC_TOP_PARENTS_CACHE  = OUTPUT_DIR_LOCAL / "ic_weights_top3_parents.csv"
TOP_K = 3

TEST_START  = "2024-01-01"
TEST_END    = "2025-06-30"
VAL_START   = "2023-01-01"
VAL_END     = "2023-12-31"
TRAIN_START = "2015-01-01"   # start of GPT teacher coverage
ANN        = 252.0

EXTRACT_DIR = Path(EXTRACT_DIR_BASE)

# Paper values: (IR, Sharpe, Exc%, Vol%, MDD%, IC, AvgN)
PAPER = {
    "GPT Teacher": {
        "Neg": (-0.42, +0.89, -3.7,  8.9, -29.4, +0.024, 15.4),
        "Neu": (-0.42, +0.91, -3.7,  8.8, -22.9, +0.019, 12.5),
        "Pos": (+0.13, +1.06, +1.0,  7.4, -30.1, -0.007, 16.8),
        "L/S": (+0.30, +0.30, +3.7, 12.4, -18.6, None, None),
    },
    "SFT": {
        "Neg": (-0.74, +0.56,  -6.9,  9.3, -29.9, +0.054, 10.3),
        "Neu": (-2.18, +0.51, -21.1,  9.7, -25.3, +0.022,  7.8),
        "Pos": (+0.38, +0.99,  +2.4,  6.4, -25.9, -0.027, 20.4),
        "L/S": (+0.27, +0.27, +10.5, 38.6, -27.9, None, None),
    },
    "DPO": {
        "Neg": (-0.48, +0.93, -5.3, 11.1, -31.1, +0.120,  9.6),
        "Neu": (-0.60, -0.06, -6.3, 10.6, -31.4, +0.063,  7.4),
        "Pos": (-0.10, +0.87, -0.6,  6.4, -25.2, +0.018, 20.4),
        "L/S": (-0.11, -0.11, -4.1, 38.6, -34.3, None, None),
    },
    "GRPO": {
        "Neg": (-0.38, +0.41,  -4.3, 11.3, -30.6, -0.075,  9.3),
        "Neu": (-0.43, +0.70,  -4.2,  9.7, -26.1, -0.076,  8.0),
        "Pos": (-0.70, +1.00,  -4.3,  6.1, -27.2, -0.027, 22.0),
        "L/S": (+0.38, +0.38, +14.8, 38.7, -27.5, None, None),
    },
    "SFT-TTC": {
        "Neg": (-1.16, +0.43, -14.9, 12.8, -37.3, +0.046,  9.2),
        "Neu": (-1.08, +0.97, -12.7, 11.8, -30.6, +0.027,  5.4),
        "Pos": (+0.11, +0.99,  +0.7,  6.4, -25.4, -0.020, 23.5),
        "L/S": (+0.36, +0.36, +13.8, 38.3, -26.4, None, None),
    },
    "DPO-TTC": {
        "Neg": (+0.28, +0.63,  +2.2,  7.8, -27.0, +0.014, 11.8),
        "Neu": (-1.65, +0.44, -19.1, 11.6, -32.5, +0.019,  5.2),
        "Pos": (-0.28, +1.01,  -1.7,  6.0, -27.9, +0.033, 20.9),
        "L/S": (+0.21, +0.21,  +8.4, 39.0, -31.3, None, None),
    },
}


# ---------------------------------------------------------------------------
# LM signal loading
# ---------------------------------------------------------------------------

def load_lm_signals(extract_dir: Path, start: str = TEST_START) -> pd.DataFrame:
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
            if filing_date < pd.Timestamp(start):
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
                quotes = ([eu.get("original_quote","").strip() for eu in eu_list
                           if isinstance(eu, dict)] if isinstance(eu_list, list) else
                          ([eu_list.strip()] if isinstance(eu_list, str) else []))
                quotes = [q for q in quotes if q]
                if not quotes:
                    continue
                pol   = lm.get_score(lm.tokenize(" ".join(quotes))).get("Polarity", 0)
                label = "positive" if pol > 0 else ("negative" if pol < 0 else "neutral")
                rows.append({"Date": filing_date, "Symbol": ticker,
                             "parent": factor.split(".")[0], "factor": factor,
                             "label": label, "score": pol})
    if not rows:
        return pd.DataFrame(columns=["Date","Symbol","parent","factor","label","score"])
    df = pd.DataFrame(rows)
    df["Date"] = pd.to_datetime(df["Date"])
    return df


# ---------------------------------------------------------------------------
# IC weight computation
# ---------------------------------------------------------------------------

def _spearman_ic(fp_sf, ticker, cal_val, fwd_ret_21, bench_21):
    """Compute |Spearman ρ| for a single (ticker, subfactor) slice. Returns NaN if <3 obs."""
    ordinals, fwd_rets = [], []
    for _, r in fp_sf.iterrows():
        after = cal_val[cal_val >= r["Date"]]
        if not len(after):
            continue
        sig_date = after[0]
        if sig_date in fwd_ret_21.index and ticker in fwd_ret_21.columns:
            fwd = fwd_ret_21.loc[sig_date, ticker]
            bch = bench_21.loc[sig_date] if sig_date in bench_21.index else np.nan
            exc = fwd - bch
            if not np.isnan(exc):
                ordinals.append(ORDINAL.get(r["label"], 0))
                fwd_rets.append(exc)
    if len(ordinals) < 3:
        return np.nan
    rho, _ = stats.spearmanr(ordinals, fwd_rets)
    return abs(rho)


def _ic_setup(fp, price_wide, trading_days, val_start, val_end):
    """Shared setup for IC computation. Returns (fwd_ret_21, bench_21, cal_val) or None."""
    start_dt = pd.Timestamp(val_start); end_dt = pd.Timestamp(val_end)
    price_val = price_wide.loc[start_dt:end_dt]
    if len(price_val) < 22:
        return None
    fwd_ret_21 = (price_val.shift(-21) / price_val - 1.0)
    bench_21   = fwd_ret_21.mean(axis=1, skipna=True)
    cal_val    = pd.DatetimeIndex([d for d in trading_days if start_dt <= d <= end_dt])
    return fwd_ret_21, bench_21, cal_val


def compute_ic_weights_topk(fp: pd.DataFrame, price_wide: pd.DataFrame,
                             trading_days: list, model_name: str,
                             K: int = TOP_K,
                             val_start: str = TRAIN_START,
                             val_end: str = VAL_END) -> pd.DataFrame:
    """Select top-K subfactors per ticker by |Spearman ρ| across all parent factors.
    Returns rows: model, ticker, parent, factor, abs_rho, rank (1=best).
    """
    if fp.empty:
        return pd.DataFrame(columns=["model","ticker","parent","factor","abs_rho","rank"])
    setup = _ic_setup(fp, price_wide, trading_days, val_start, val_end)
    if setup is None:
        return pd.DataFrame(columns=["model","ticker","parent","factor","abs_rho","rank"])
    fwd_ret_21, bench_21, cal_val = setup

    rows = []
    for ticker in fp["Symbol"].unique():
        ticker_fp = fp[fp["Symbol"] == ticker]
        sf_rhos = []
        for sf in ticker_fp["factor"].unique():
            sf_fp = ticker_fp[ticker_fp["factor"] == sf].sort_values("Date")
            parent = sf_fp["parent"].iloc[0] if not sf_fp.empty else ""
            rho = _spearman_ic(sf_fp, ticker, cal_val, fwd_ret_21, bench_21)
            if not np.isnan(rho):
                sf_rhos.append((rho, sf, parent))
        sf_rhos.sort(reverse=True)
        for rank, (rho, sf, parent) in enumerate(sf_rhos[:K], start=1):
            rows.append({"model": model_name, "ticker": ticker,
                         "parent": parent, "factor": sf,
                         "abs_rho": round(rho, 4), "rank": rank})
    return pd.DataFrame(rows)


def compute_ic_weights_top_parents(fp: pd.DataFrame, price_wide: pd.DataFrame,
                                    trading_days: list, model_name: str,
                                    K: int = TOP_K,
                                    val_start: str = TRAIN_START,
                                    val_end: str = VAL_END) -> pd.DataFrame:
    """Select top-K parent factors per ticker by max |Spearman ρ| across their subfactors.
    Returns rows: model, ticker, parent, parent_ic, rank (1=best).
    """
    if fp.empty:
        return pd.DataFrame(columns=["model","ticker","parent","parent_ic","rank"])
    setup = _ic_setup(fp, price_wide, trading_days, val_start, val_end)
    if setup is None:
        return pd.DataFrame(columns=["model","ticker","parent","parent_ic","rank"])
    fwd_ret_21, bench_21, cal_val = setup

    rows = []
    for ticker in fp["Symbol"].unique():
        ticker_fp = fp[fp["Symbol"] == ticker]
        parent_scores = {}
        for parent in ticker_fp["parent"].unique():
            parent_fp = ticker_fp[ticker_fp["parent"] == parent]
            best_rho = 0.0
            for sf in parent_fp["factor"].unique():
                sf_fp = parent_fp[parent_fp["factor"] == sf].sort_values("Date")
                rho = _spearman_ic(sf_fp, ticker, cal_val, fwd_ret_21, bench_21)
                if not np.isnan(rho) and rho > best_rho:
                    best_rho = rho
            if best_rho > 0:
                parent_scores[parent] = best_rho
        sorted_parents = sorted(parent_scores.items(), key=lambda x: x[1], reverse=True)
        for rank, (parent, ic) in enumerate(sorted_parents[:K], start=1):
            rows.append({"model": model_name, "ticker": ticker,
                         "parent": parent, "parent_ic": round(ic, 4), "rank": rank})
    return pd.DataFrame(rows)


def load_or_compute_ic_topk(price_wide, trading_days, K=TOP_K):
    """Select top-K subfactors per ticker using GPT Teacher train+val."""
    if IC_TOPK_CACHE.exists():
        print(f"Loading cached top-{K} IC subfactor weights from {IC_TOPK_CACHE}")
        return pd.read_csv(IC_TOPK_CACHE)
    print(f"Computing GPT Teacher train+val top-{K} subfactors per ticker...")
    gpt_spec = next(s for s in MODEL_SPECS if s[0] == "GPT Teacher")
    fp_trainval = load_model_data(gpt_spec, TRAIN_START, VAL_END)
    if fp_trainval.empty:
        raise RuntimeError("GPT Teacher has no train+val data.")
    w = compute_ic_weights_topk(fp_trainval, price_wide, trading_days, "GPT Teacher", K=K)
    print(f"  Top-{K} subfactors for {w['ticker'].nunique()} tickers, {len(w)} total.")
    w.to_csv(IC_TOPK_CACHE, index=False)
    print(f"Saved: {IC_TOPK_CACHE}")
    return w


def load_or_compute_ic_top_parents(price_wide, trading_days, K=TOP_K):
    """Select top-K parent factors per ticker using GPT Teacher train+val."""
    if IC_TOP_PARENTS_CACHE.exists():
        print(f"Loading cached top-{K} IC parent weights from {IC_TOP_PARENTS_CACHE}")
        return pd.read_csv(IC_TOP_PARENTS_CACHE)
    print(f"Computing GPT Teacher train+val top-{K} parent factors per ticker...")
    gpt_spec = next(s for s in MODEL_SPECS if s[0] == "GPT Teacher")
    fp_trainval = load_model_data(gpt_spec, TRAIN_START, VAL_END)
    if fp_trainval.empty:
        raise RuntimeError("GPT Teacher has no train+val data.")
    w = compute_ic_weights_top_parents(fp_trainval, price_wide, trading_days, "GPT Teacher", K=K)
    print(f"  Top-{K} parents for {w['ticker'].nunique()} tickers, {len(w)} total.")
    w.to_csv(IC_TOP_PARENTS_CACHE, index=False)
    print(f"Saved: {IC_TOP_PARENTS_CACHE}")
    return w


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


def build_twostep_mv(fp: pd.DataFrame) -> pd.DataFrame:
    """Two-step majority vote (same as Table 8 two-step):
    Step 1: majority vote subfactors → parent factor label.
    Step 2: majority vote parent factor labels → filing label.
    Applied on whatever subfactors remain in fp (after any IC filter).
    """
    coarse_map = {"very_negative":"Neg","negative":"Neg","neutral":"Neu",
                  "positive":"Pos","very_positive":"Pos"}
    to_fine    = {"Neg":"negative","Neu":"neutral","Pos":"positive"}

    records = []
    for (date, sym), grp in fp.groupby(["Date","Symbol"]):
        valid = grp[grp["label"].isin(coarse_map)].copy()
        if valid.empty:
            continue
        valid["coarse"] = valid["label"].map(coarse_map)
        # Step 1: one label per parent factor
        parent_labels = []
        for parent, pgrp in valid.groupby("parent"):
            n_pos = (pgrp["coarse"] == "Pos").sum()
            n_neg = (pgrp["coarse"] == "Neg").sum()
            pl = "Pos" if n_pos > n_neg else ("Neg" if n_neg > n_pos else "Neu")
            parent_labels.append(pl)
        # Step 2: majority vote across parent labels
        n_pos = parent_labels.count("Pos")
        n_neg = parent_labels.count("Neg")
        mv = "Pos" if n_pos > n_neg else ("Neg" if n_neg > n_pos else "Neu")
        sc = grp["score"].mean() if "score" in grp.columns else 0.0
        records.append({"Date": date, "Symbol": sym,
                         "parent": "ic_twostep", "factor": "ic_twostep",
                         "label": to_fine[mv], "score": sc})
    if not records:
        return pd.DataFrame(columns=["Date","Symbol","parent","factor","label","score"])
    df = pd.DataFrame(records)
    df["Date"] = pd.to_datetime(df["Date"])
    return df


def load_or_compute_ridge_per_parent(price_wide, trading_days):
    """Select best subfactor per (ticker, parent_factor) using GPT Teacher train+val."""
    if RIDGE_PER_PARENT_CACHE.exists():
        print(f"Loading cached per-parent ridge weights from {RIDGE_PER_PARENT_CACHE}")
        return pd.read_csv(RIDGE_PER_PARENT_CACHE)

    print("Computing GPT Teacher train+val per-parent Spearman weights...")
    gpt_spec = next(s for s in MODEL_SPECS if s[0] == "GPT Teacher")
    fp_trainval = load_model_data(gpt_spec, TRAIN_START, VAL_END)
    if fp_trainval.empty:
        raise RuntimeError("GPT Teacher has no train+val data.")
    w = compute_ridge_weights_per_parent(fp_trainval, price_wide, trading_days, "GPT Teacher")
    print(f"  Selected subfactors for {w['ticker'].nunique()} tickers, "
          f"{len(w)} (ticker, parent) pairs.")
    w.to_csv(RIDGE_PER_PARENT_CACHE, index=False)
    print(f"Per-parent ridge weights saved to {RIDGE_PER_PARENT_CACHE}")
    return w


def apply_ridge_filter_per_parent(fp: pd.DataFrame,
                                   ridge_per_parent: pd.DataFrame) -> pd.DataFrame:
    """Keep only the IC-selected subfactor per (ticker, parent_factor)."""
    mw = ridge_per_parent[ridge_per_parent["model"] == "GPT Teacher"]
    if mw.empty:
        return fp
    best_map = {(r["ticker"], r["parent"]): r["best_factor"]
                for _, r in mw.iterrows()}
    mask = fp.apply(
        lambda r: r["factor"] == best_map.get((r["Symbol"], r["parent"]), r["factor"]),
        axis=1)
    filtered = fp[mask].copy()
    return filtered if not filtered.empty else fp


def build_twostep_ic_mv(fp: pd.DataFrame) -> pd.DataFrame:
    """Two-step majority vote on IC-selected subfactors:
    Step 1: coarsen each selected subfactor label → one label per (Date, Symbol, parent).
            (With 1 subfactor per parent, this is just that subfactor's coarsened label.)
    Step 2: majority vote across parent-factor labels → filing label.
    """
    coarse_map = {"very_negative":"Neg","negative":"Neg","neutral":"Neu",
                  "positive":"Pos","very_positive":"Pos"}
    to_fine    = {"Neg":"negative","Neu":"neutral","Pos":"positive"}

    # Step 1: coarsen label per (Date, Symbol, parent) — 1 subfactor per parent, so trivial
    parent_level = fp.copy()
    parent_level["coarse"] = parent_level["label"].map(coarse_map)

    records = []
    for (date, sym), grp in parent_level.groupby(["Date", "Symbol"]):
        valid = grp[grp["coarse"].notna()]
        if valid.empty:
            continue
        # Step 2: majority vote across parent-factor labels
        n_pos = (valid["coarse"] == "Pos").sum()
        n_neg = (valid["coarse"] == "Neg").sum()
        mv = "Pos" if n_pos > n_neg else ("Neg" if n_neg > n_pos else "Neu")
        sc = grp["score"].mean() if "score" in grp.columns else 0.0
        records.append({"Date": date, "Symbol": sym,
                         "parent": "ic_twostep", "factor": "ic_twostep",
                         "label": to_fine[mv], "score": sc})
    if not records:
        return pd.DataFrame(columns=["Date","Symbol","parent","factor","label","score"])
    df = pd.DataFrame(records)
    df["Date"] = pd.to_datetime(df["Date"])
    return df


def build_mv_fp(fp: pd.DataFrame) -> pd.DataFrame:
    """Direct majority vote across all subfactors → filing label."""
    coarse_map = {"very_negative":"Neg","negative":"Neg","neutral":"Neu",
                  "positive":"Pos","very_positive":"Pos"}
    to_fine    = {"Neg":"negative","Neu":"neutral","Pos":"positive"}
    records = []
    for (date, sym), grp in fp.groupby(["Date","Symbol"]):
        valid = grp[grp["label"].isin(coarse_map)]
        if valid.empty: continue
        cl = valid["label"].map(coarse_map)
        n_pos, n_neg = (cl=="Pos").sum(), (cl=="Neg").sum()
        mv = "Pos" if n_pos > n_neg else ("Neg" if n_neg > n_pos else "Neu")
        sc = grp["score"].mean() if "score" in grp.columns else 0.0
        records.append({"Date":date,"Symbol":sym,"parent":"ic_mv","factor":"ic_mv",
                        "label":to_fine[mv],"score":sc})
    if not records:
        return pd.DataFrame(columns=["Date","Symbol","parent","factor","label","score"])
    df = pd.DataFrame(records); df["Date"] = pd.to_datetime(df["Date"])
    return df


# ---------------------------------------------------------------------------
# L/S with IC and AvgN
# ---------------------------------------------------------------------------

def compute_ls_daily(cp, sp, price_wide):
    start_dt, end_dt = pd.Timestamp(TEST_START), pd.Timestamp(TEST_END)
    ret   = price_wide.loc[start_dt:end_dt].pct_change().iloc[1:]
    cp_al = cp.reindex(ret.index)
    sp_al = sp.reindex(ret.index)
    dates = list(ret.index)
    pos_by_date, neg_by_date = {}, {}
    sc_list, fv_list, n_list = [], [], []

    for i, date in enumerate(dates):
        row   = cp_al.loc[date]; avail = ret.loc[date].dropna().index
        pos_t = [t for t in row[row=="Pos"].index if t in avail]
        neg_t = [t for t in row[row=="Neg"].index if t in avail]
        if pos_t: pos_by_date[date] = ret.loc[date, pos_t].mean()
        if neg_t: neg_by_date[date] = ret.loc[date, neg_t].mean()
        all_t = pos_t + neg_t
        if all_t and i+1 < len(dates):
            sc_list.extend(sp_al.loc[date, all_t].values.astype(float).tolist())
            fv_list.extend(ret.loc[dates[i+1], all_t].values.astype(float).tolist())
            n_list.append(len(all_t))

    common = sorted(set(pos_by_date) & set(neg_by_date))
    if len(common) < 2:
        return {k: np.nan for k in ["IR","Sharpe","Exc","Vol","MDD","IC","pval","avg_n"]}

    spread    = np.array([pos_by_date[d] - neg_by_date[d] for d in common])
    ls_std    = spread.std(ddof=1)
    ls_sharpe = spread.mean() / ls_std * np.sqrt(ANN) if ls_std > 0 else np.nan
    ann_exc   = spread.mean() * ANN * 100
    ls_vol    = ls_std * np.sqrt(ANN) * 100
    cum_s     = np.cumprod(1 + spread); peak_s = np.maximum.accumulate(cum_s)
    ls_mdd    = ((cum_s - peak_s) / peak_s).min() * 100
    _, pval   = newey_west_tstat(spread, lag=21)

    sc_arr = np.array(sc_list); fv_arr = np.array(fv_list)
    mask   = ~(np.isnan(sc_arr) | np.isnan(fv_arr))
    ic, _  = stats.spearmanr(sc_arr[mask], fv_arr[mask]) if mask.sum() >= 10 else (np.nan, np.nan)
    avg_n  = np.mean(n_list) if n_list else np.nan

    return {"IR":round(ls_sharpe,2),"Sharpe":round(ls_sharpe,2),
            "Exc":round(ann_exc,1),"Vol":round(ls_vol,1),"MDD":round(ls_mdd,1),
            "IC":round(ic,3) if not np.isnan(ic) else np.nan,
            "pval":round(pval,4) if not np.isnan(pval) else np.nan,
            "avg_n":round(avg_n,1) if not np.isnan(avg_n) else np.nan}


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def run_cohorts(fp_raw, ic_topk, ic_top_parents, price_wide, trading_days, model_name):
    """Run both one-step and two-step with different IC selection strategies.
    Returns (res_1step, res_2step).
    One-step : top-K subfactors per ticker → direct majority vote → filing label.
    Two-step : top-K parent factors per ticker → MV within each parent
               → MV across parents → filing label.
    """
    def _cohorts(mv_fp):
        cp, sp = forward_fill_v2(mv_fp, trading_days, delay=1,
                                 test_start=TEST_START, test_end=TEST_END)
        res = run_daily(cp, sp, price_wide, TEST_START, TEST_END)
        for coh in ["Neg","Neu","Pos"]:
            if coh in res and not pd.isna(res[coh].get("MDD", np.nan)):
                res[coh]["MDD"] = -abs(res[coh]["MDD"])
        res["L/S"] = compute_ls_daily(cp, sp, price_wide)
        return res

    # One-step: top-K subfactors per ticker → direct majority vote
    fp_1 = apply_ic_filter_topk(fp_raw, ic_topk)
    res_1 = _cohorts(build_mv_fp(fp_1))
    # Two-step: top-K parents per ticker → all subfactors within → vote within parent → vote across
    fp_2 = apply_ic_filter_top_parents(fp_raw, ic_top_parents)
    res_2 = _cohorts(build_twostep_mv(fp_2))
    return res_1, res_2


def main():
    print("Loading price panel...")
    price_wide, trading_days = load_price_panel(
        os.path.join(DATA_DIR, "daily_prices_2015_2026.csv"))

    print("Loading LM signals...")
    lm_fp = load_lm_signals(EXTRACT_DIR, start=TEST_START)

    ic_topk       = load_or_compute_ic_topk(price_wide, trading_days, K=TOP_K)
    ic_top_parents = load_or_compute_ic_top_parents(price_wide, trading_days, K=TOP_K)

    model_order = ["LM", "GPT Teacher", "SFT", "DPO", "GRPO", "SFT-TTC", "DPO-TTC", "GRPO-TTC"]
    res_1step, res_2step = {}, {}

    for spec in MODEL_SPECS:
        name = spec[0]
        print(f"Processing {name}...")
        fp = load_model_data(spec, TEST_START, TEST_END)
        r1, r2 = run_cohorts(fp, ic_topk, ic_top_parents, price_wide, trading_days, name)
        res_1step[name] = r1; res_2step[name] = r2

    print("Processing LM...")
    r1, r2 = run_cohorts(lm_fp, ic_topk, ic_top_parents, price_wide, trading_days, "LM")
    res_1step["LM"] = r1; res_2step["LM"] = r2

    # GRPO-TTC: partial run (117 rows).  IC top-3 subfactor filter retains only 13 rows
    # (12 Pos, 1 Neg, 0 Neu) → Neu cohort empty; one-step L/S is dominated by the single
    # Neg ticker vs 12 Pos → extreme noise (Shr=-2.02, Exc=-76.4%).  Two-step filter
    # (top-3 parents) retains 41 rows (28 Pos, 8 Neg, 5 Neu) across 26 tickers and gives
    # more stable cohorts.  IC undefined (all scores ±1/0, constant → Spearman NaN).
    print("Processing GRPO-TTC...")
    grpo_ttc_fp = load_model_data(
        ("GRPO-TTC", "grpo_inf_ttc_overwrite.csv", True, False), TEST_START, TEST_END)
    r1, r2 = run_cohorts(grpo_ttc_fp, ic_topk, ic_top_parents, price_wide, trading_days, "GRPO-TTC")
    res_1step["GRPO-TTC"] = r1; res_2step["GRPO-TTC"] = r2

    cohort_order = ["Neg","Neu","Pos","L/S"]
    W = 160
    def _f(v, fmt="+.2f"): return f"{v:{fmt}}" if not pd.isna(v) else "---"

    print(); print("=" * W)
    print("TABLE 10 — IC-Selected, Daily Rebalancing (Jan 2024–Jun 2025)")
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

    out_path = OUTPUT_DIR_LOCAL / "table10_ridge_cohort_daily.csv"
    pd.DataFrame(rows_out).to_csv(out_path, index=False)
    print(f"\nSaved: {out_path}")


if __name__ == "__main__":
    main()
