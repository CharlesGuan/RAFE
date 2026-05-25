"""
Table 10 (tab:cohort_majority_monthly) — 3-cohort filing-level majority-vote
performance, monthly rebalancing (24 periods, Jan 2024 – Jan 2026).

Majority vote rule
------------------
For each (Ticker, filing_date): count coarse Pos (positive/very_positive) and
Neg (negative/very_negative) labels across all factors; majority wins; ties → Neu.

Portfolio construction
----------------------
- Signal forward-filled at t+1 from filing date; cohort assigned at first
  trading day of each month; buy-and-hold until first trading day of next month.
- Equal-weight cohort return per period; benchmark = all tickers in price panel.
- Sharpe (cohorts): mean_raw / std_raw * sqrt(12)  [no RF; consistent with utils.py].
- L/S Sharpe: mean(Pos_ret - Neg_ret) / std(spread) * sqrt(12); RF=0.
  Spread computed from actual monthly period returns (same method as Table 6).
- MDD: max drawdown on cumulative raw cohort return.
- IC: Spearman(mean filing score, next-period return) across all Pos+Neg tickers.
- AvgN (L/S): average total long+short tickers per period.

LM baseline
-----------
Scored from TASK13 audit evidence_used[*].original_quote with pysentiment2 LM dict.

Sources
-------
GPT teacher   : data/Extract/ TASK13_AUDIT JSON files
Learned models: data/sft_inf.csv, dpo_inf.csv, grpo_inf.csv,
                sft_inf_ttc.csv, dpo_inf_ttc.csv
LM baseline   : TASK13_AUDIT evidence_used scored with pysentiment2 LM dict
Prices        : data/daily_prices_2015_2026.csv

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

TEST_START = "2024-01-01"
TEST_END   = "2025-07-31"   # 18 periods through Jun 2025
ANN        = 12.0

EXTRACT_DIR = Path(EXTRACT_DIR_BASE)

# Paper values after two-step majority-vote aggregation: (IR, Sharpe, Exc%, Vol%, MDD%, IC, AvgN)
PAPER = {
    "GPT Teacher": {
        "Neg": (-0.03, +1.04,  -0.3, 10.2, -14.4, -0.01, 15.9),
        "Neu": (+0.68, +1.24,  +5.0,  7.3, -14.9, +0.16, 10.2),
        "Pos": (-0.09, +1.11,  -0.8,  8.7, -11.1, +0.02, 19.4),
        "L/S": (-0.03, -0.03,  -0.5, 15.0,  -3.1, None, None),
    },
    "SFT": {
        "Neg": (-0.15, +0.81,  -2.0, 13.6, -22.7, -0.06, 10.8),
        "Neu": (-0.85, +0.67,  -8.6, 10.1, -17.1, -0.00,  7.8),
        "Pos": (+0.25, +1.37,  +1.9,  7.7,  -9.4, +0.05, 26.0),
        "L/S": (+0.21, +0.21,  +4.0, 18.9,  -9.4, None, None),
    },
    "DPO": {
        "Neg": (-0.41, +0.68,  -5.3, 12.8, -22.2, +0.01,  9.5),
        "Neu": (+0.19, +1.00,  +2.3, 12.0, -10.6, -0.02,  8.4),
        "Pos": (-0.50, +1.08,  -3.7,  7.3, -13.1, +0.05, 26.9),
        "L/S": (+0.09, +0.09,  +1.6, 18.1,  -4.1, None, None),
    },
    "GRPO": {
        "Neg": (-0.89, +0.37, -12.9, 14.5, -29.0, +0.13,  8.5),
        "Neu": (+0.75, +1.38,  +7.5, 10.0, -13.3, +0.11,  8.6),
        "Pos": (-0.12, +1.21,  -1.0,  8.4,  -9.9, +0.09, 27.6),
        "L/S": (+0.60, +0.60, +11.9, 20.0,  -4.8, None, None),
    },
    "SFT-TTC": {
        "Neg": (-0.82, +0.48, -10.6, 12.9, -26.3, -0.04, 10.4),
        "Neu": (+0.40, +1.25,  +4.6, 11.5, -13.8, +0.11,  7.2),
        "Pos": (+0.31, +1.36,  +2.0,  6.6, -10.2, +0.06, 26.5),
        "L/S": (+0.74, +0.74, +12.6, 17.1,  -6.8, None, None),
    },
    "DPO-TTC": {
        "Neg": (-1.04, +0.48, -11.6, 11.1, -25.1, -0.01, 11.9),
        "Neu": (+1.72, +1.72, +19.5, 11.4, -11.9, +0.11,  9.2),
        "Pos": (-0.77, +0.94,  -6.3,  8.2, -10.5, -0.02, 23.8),
        "L/S": (+0.36, +0.36,  +5.4, 14.8,  -7.3, None, None),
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
            if filing_date < pd.Timestamp(TEST_START):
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
                quotes = []
                if isinstance(eu_list, list):
                    for eu in eu_list:
                        q = eu.get("original_quote", "").strip() if isinstance(eu, dict) else ""
                        if q:
                            quotes.append(q)
                elif isinstance(eu_list, str) and eu_list.strip():
                    quotes.append(eu_list.strip())
                if not quotes:
                    continue
                combined = " ".join(quotes)
                pol   = lm.get_score(lm.tokenize(combined)).get("Polarity", 0)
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
# Majority-vote filing collapse (one-step and two-step)
# ---------------------------------------------------------------------------

def build_onestep_fp(fp: pd.DataFrame) -> pd.DataFrame:
    """
    One-step majority vote: direct MV across ALL subfactor labels → one filing
    label.  Neutral labels abstain; Pos=Neg ties resolve to Neu.

    Note on GRPO/GRPO-TTC near-binary scores: RL training collapses prediction
    uncertainty.  GRPO uses K=2 GRPO samples with directional reward alignment;
    GRPO-TTC takes majority of K=3 samples.  In both cases predictions are
    either fully confident (score ±1) or result from a complete tie (score 0).
    When Neg and Pos votes tie in the filing-level vote the mean score is
    exactly 0.0, making Spearman IC undefined (displayed as '---').
    """
    from utils import coarse as _coarse
    to_fine = {"Neg": "negative", "Neu": "neutral", "Pos": "positive"}
    records = []
    for (date, sym), grp in fp.groupby(["Date", "Symbol"]):
        cl = grp["label"].map(_coarse)
        n_pos, n_neg = (cl == "Pos").sum(), (cl == "Neg").sum()
        mv = "Pos" if n_pos > n_neg else ("Neg" if n_neg > n_pos else "Neu")
        records.append({"Date": date, "Symbol": sym,
                        "parent": "majority", "factor": "majority",
                        "label": to_fine[mv], "score": grp["score"].mean()})
    if not records:
        return pd.DataFrame(columns=["Date", "Symbol", "parent", "factor", "label", "score"])
    df = pd.DataFrame(records)
    df["Date"] = pd.to_datetime(df["Date"])
    return df


def build_mv_fp(fp: pd.DataFrame) -> pd.DataFrame:
    """
    Two-step majority vote (consistent with Tables 3 & 4):
    Step 1: majority vote across subfactors → one label per (Date, Symbol, parent factor).
    Step 2: majority vote across parent-factor labels → one filing label.
    """
    from utils import coarse as _coarse
    to_fine = {"Neg": "negative", "Neu": "neutral", "Pos": "positive"}

    def _agg(g):
        cl = g["label"].map(_coarse)
        n_pos, n_neg = (cl == "Pos").sum(), (cl == "Neg").sum()
        mv = "Pos" if n_pos > n_neg else ("Neg" if n_neg > n_pos else "Neu")
        return pd.Series({"label": to_fine[mv], "score": g["score"].mean()})

    parent_level = (fp.groupby(["Date", "Symbol", "parent"])
                    .apply(_agg, include_groups=False).reset_index())

    records = []
    for (date, sym), grp in parent_level.groupby(["Date", "Symbol"]):
        cl = grp["label"].map(_coarse)
        n_pos, n_neg = (cl == "Pos").sum(), (cl == "Neg").sum()
        mv = "Pos" if n_pos > n_neg else ("Neg" if n_neg > n_pos else "Neu")
        records.append({"Date": date, "Symbol": sym,
                        "parent": "majority", "factor": "majority",
                        "label": to_fine[mv], "score": grp["score"].mean()})

    if not records:
        return pd.DataFrame(columns=["Date","Symbol","parent","factor","label","score"])
    df = pd.DataFrame(records)
    df["Date"] = pd.to_datetime(df["Date"])
    return df


# ---------------------------------------------------------------------------
# Monthly L/S (actual spread series with IC and AvgN)
# ---------------------------------------------------------------------------

def compute_ls_monthly(
    cp: pd.DataFrame,
    sp: pd.DataFrame,
    price_wide: pd.DataFrame,
    trading_days: list,
    test_start: str = TEST_START,
    test_end:   str = TEST_END,
) -> dict:
    """
    L/S monthly: Pos buy-and-hold return minus Neg buy-and-hold return per period.
    IC = Spearman(mean score at entry, next-period return) across all Pos+Neg tickers.
    AvgN = average total long+short tickers per period.
    """
    ftds = first_trading_days(trading_days, test_start, test_end)
    if len(ftds) < 2:
        return {k: np.nan for k in ["IR","Sharpe","Exc","Vol","MDD","IC","pval","avg_n"]}

    spread_list, sc_list, fv_list, n_list = [], [], [], []

    for i in range(len(ftds) - 1):
        entry_day = ftds[i]
        exit_day  = ftds[i + 1]
        if entry_day not in cp.index:
            continue

        price_sub  = price_wide.loc[entry_day:exit_day]
        if len(price_sub) < 2:
            continue
        period_ret = (price_sub.iloc[-1] / price_sub.iloc[0]) - 1.0
        avail      = period_ret.dropna().index

        cohort_row = cp.loc[entry_day]
        score_row  = sp.loc[entry_day] if entry_day in sp.index else pd.Series(dtype=float)

        pos_t = [t for t in cohort_row[cohort_row == "Pos"].index if t in avail]
        neg_t = [t for t in cohort_row[cohort_row == "Neg"].index if t in avail]

        if not pos_t or not neg_t:
            continue

        pos_r = period_ret[pos_t].mean()
        neg_r = period_ret[neg_t].mean()
        spread_list.append(pos_r - neg_r)
        n_list.append(len(pos_t) + len(neg_t))

        # IC: score at entry vs next period return
        if i + 1 < len(ftds) - 1:
            next_entry = ftds[i + 1]
            next_exit  = ftds[i + 2]
            price_next = price_wide.loc[next_entry:next_exit]
            if len(price_next) >= 2:
                fwd_ret = (price_next.iloc[-1] / price_next.iloc[0]) - 1.0
            else:
                fwd_ret = pd.Series(np.nan, index=period_ret.index)
        else:
            fwd_ret = pd.Series(np.nan, index=period_ret.index)

        all_t = pos_t + neg_t
        if len(score_row) > 0:
            sv = score_row.reindex(all_t).values.astype(float)
        else:
            sv = np.full(len(all_t), np.nan)
        fv = fwd_ret.reindex(all_t).values.astype(float)
        sc_list.extend(sv.tolist())
        fv_list.extend(fv.tolist())

    if len(spread_list) < 2:
        return {k: np.nan for k in ["IR","Sharpe","Exc","Vol","MDD","IC","pval","avg_n"]}

    spread    = np.array(spread_list)
    ls_std    = spread.std(ddof=1)
    ls_sharpe = spread.mean() / ls_std * np.sqrt(ANN) if ls_std > 0 else np.nan
    ann_exc   = spread.mean() * ANN * 100
    ls_vol    = ls_std * np.sqrt(ANN) * 100
    cum_s     = np.cumprod(1 + spread)
    peak_s    = np.maximum.accumulate(cum_s)
    ls_mdd    = ((cum_s - peak_s) / peak_s).min() * 100
    _, pval   = newey_west_tstat(spread, lag=1)

    sc_arr = np.array(sc_list); fv_arr = np.array(fv_list)
    mask   = ~(np.isnan(sc_arr) | np.isnan(fv_arr))
    ic, _  = stats.spearmanr(sc_arr[mask], fv_arr[mask]) if mask.sum() >= 5 else (np.nan, np.nan)
    avg_n  = np.mean(n_list) if n_list else np.nan

    return {
        "IR":    round(ls_sharpe, 2),
        "Sharpe":round(ls_sharpe, 2),
        "Exc":   round(ann_exc,   1),
        "Vol":   round(ls_vol,    1),
        "MDD":   round(ls_mdd,    1),
        "IC":    round(ic,        3) if not np.isnan(ic) else np.nan,
        "pval":  round(pval,      4) if not np.isnan(pval) else np.nan,
        "avg_n": round(avg_n,     1) if not np.isnan(avg_n) else np.nan,
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    print("Loading price panel...")
    price_wide, trading_days = load_price_panel(
        os.path.join(DATA_DIR, "daily_prices_2015_2026.csv")
    )

    model_order = ["LM", "GPT Teacher", "SFT", "DPO", "GRPO", "SFT-TTC", "DPO-TTC", "GRPO-TTC"]
    all_results  = {}   # two-step
    all_results1 = {}   # one-step (GRPO-TTC only)

    for spec in MODEL_SPECS:
        name = spec[0]
        print(f"Processing {name}...")
        fp    = load_model_data(spec, TEST_START, TEST_END)
        mv_fp = build_mv_fp(fp)
        cp, sp = forward_fill_v2(mv_fp, trading_days, delay=1,
                                 test_start=TEST_START, test_end=TEST_END)
        cohort_res = run_monthly(cp, sp, price_wide, trading_days, TEST_START, TEST_END)
        cohort_res["L/S"] = compute_ls_monthly(cp, sp, price_wide, trading_days)
        # negate MDD for cohorts (run_monthly returns positive MDD)
        for coh in ["Neg","Neu","Pos"]:
            if coh in cohort_res and not pd.isna(cohort_res[coh].get("MDD", np.nan)):
                cohort_res[coh]["MDD"] = -abs(cohort_res[coh]["MDD"])
        all_results[name] = cohort_res

    print("Loading LM signals...")
    lm_fp = load_lm_signals(EXTRACT_DIR)
    for step, builder, store in [("1step", build_onestep_fp, all_results1),
                                  ("2step", build_mv_fp,      all_results)]:
        lm_mv_fp = builder(lm_fp)
        cp_lm, sp_lm = forward_fill_v2(lm_mv_fp, trading_days, delay=1,
                                       test_start=TEST_START, test_end=TEST_END)
        lm_res = run_monthly(cp_lm, sp_lm, price_wide, trading_days, TEST_START, TEST_END)
        lm_res["L/S"] = compute_ls_monthly(cp_lm, sp_lm, price_wide, trading_days)
        for coh in ["Neg","Neu","Pos"]:
            if coh in lm_res and not pd.isna(lm_res[coh].get("MDD", np.nan)):
                lm_res[coh]["MDD"] = -abs(lm_res[coh]["MDD"])
        store["LM"] = lm_res

    # GRPO-TTC (partial run) — both one-step and two-step
    print("Processing GRPO-TTC (one-step and two-step)...")
    grpo_ttc_spec = ("GRPO-TTC", "grpo_inf_ttc_overwrite.csv", True, False)
    fp_gttc = load_model_data(grpo_ttc_spec, TEST_START, TEST_END)
    for step, builder, store in [("1step", build_onestep_fp, all_results1),
                                  ("2step", build_mv_fp,      all_results)]:
        mv_fp = builder(fp_gttc)
        cp, sp = forward_fill_v2(mv_fp, trading_days, delay=1,
                                 test_start=TEST_START, test_end=TEST_END)
        res = run_monthly(cp, sp, price_wide, trading_days, TEST_START, TEST_END)
        res["L/S"] = compute_ls_monthly(cp, sp, price_wide, trading_days)
        for coh in ["Neg","Neu","Pos"]:
            if coh in res and not pd.isna(res[coh].get("MDD", np.nan)):
                res[coh]["MDD"] = -abs(res[coh]["MDD"])
        store["GRPO-TTC"] = res

    # ------------------------------------------------------------------
    # Print
    # ------------------------------------------------------------------
    cohort_order = ["Neg","Neu","Pos","L/S"]
    hdr = (f"{'Model':<12} {'Cohort':<6}  {'IR':>6}  {'Sharpe':>6}  "
           f"{'Exc%':>7}  {'Vol%':>6}  {'MDD%':>7}  {'IC':>7}  {'AvgN':>6}")
    sep = "-" * len(hdr)
    print(); print("=" * len(hdr))
    print("Table 10: Filing-Level Majority-Vote Cohorts — Monthly Rebalancing")
    print("=" * len(hdr)); print(hdr); print(sep)

    rows_out  = []
    mismatches = []

    for model in model_order:
        res = all_results.get(model, {})
        for coh in cohort_order:
            m      = res.get(coh, {})
            ir     = m.get("IR",     np.nan)
            sharpe = m.get("Sharpe", np.nan)
            exc    = m.get("Exc",    np.nan)
            vol    = m.get("Vol",    np.nan)
            mdd    = m.get("MDD",    np.nan)
            ic     = m.get("IC",     np.nan)
            avgn   = m.get("avg_n",  np.nan)

            def _f(v, fmt="+.2f"):
                return f"{v:{fmt}}" if not pd.isna(v) else "---"

            print(f"{model:<12} {coh:<6}  {_f(ir):>6}  {_f(sharpe):>6}  "
                  f"{_f(exc,'+.1f'):>7}  "
                  f"{f'{vol:.1f}' if not pd.isna(vol) else '---':>6}  "
                  f"{_f(mdd,'+.1f'):>7}  {_f(ic):>7}  "
                  f"{f'{avgn:.1f}' if not pd.isna(avgn) else '---':>6}")

            if model in PAPER and coh in PAPER[model]:
                pv = PAPER[model][coh]
                for val, pap, lbl in [
                    (ir, pv[0], "IR"), (sharpe, pv[1], "Sharpe"),
                    (exc, pv[2], "Exc"), (vol, pv[3], "Vol"), (mdd, pv[4], "MDD"),
                ]:
                    if pap is not None and not pd.isna(val):
                        if abs(round(float(val), 2) - round(float(pap), 2)) > 0.05:
                            mismatches.append(f"{model}|{coh}|{lbl}: {val:.2f} vs paper {pap}")

            rows_out.append({
                "Model": model, "Cohort": coh,
                "IR":    round(ir,    2) if not pd.isna(ir)    else np.nan,
                "Sharpe":round(sharpe,2) if not pd.isna(sharpe) else np.nan,
                "Exc":   round(exc,   1) if not pd.isna(exc)   else np.nan,
                "Vol":   round(vol,   1) if not pd.isna(vol)   else np.nan,
                "MDD":   round(mdd,   1) if not pd.isna(mdd)   else np.nan,
                "IC":    round(ic,    3) if not pd.isna(ic)    else np.nan,
                "AvgN":  round(avgn,  1) if not pd.isna(avgn)  else np.nan,
            })
        print(sep)

    print()
    if mismatches:
        print(f"Mismatches vs paper ({len(mismatches)}):")
        for mm in mismatches:
            print(f"  {mm}")
    else:
        print("All values match paper (within tolerance).")

    # Append LM one-step and two-step rows
    for step, store in [("1step", all_results1), ("2step", all_results)]:
        for coh in cohort_order:
            m = store.get("LM", {}).get(coh, {})
            rows_out.append({
                "Model": "LM", "Cohort": coh, "Step": step,
                "IR":    round(m.get("IR",    np.nan), 2),
                "Sharpe":round(m.get("Sharpe",np.nan), 2),
                "Exc":   round(m.get("Exc",   np.nan), 1),
                "Vol":   round(m.get("Vol",   np.nan), 1),
                "MDD":   round(m.get("MDD",   np.nan), 1),
                "IC":    round(m.get("IC",    np.nan), 3),
                "AvgN":  round(m.get("avg_n", np.nan), 1),
            })

    # Append GRPO-TTC one-step and two-step rows
    for step, store in [("1step", all_results1), ("2step", all_results)]:
        for coh in cohort_order:
            m = store.get("GRPO-TTC", {}).get(coh, {})
            rows_out.append({
                "Model": "GRPO-TTC", "Cohort": coh, "Step": step,
                "IR":    round(m.get("IR",    np.nan), 2),
                "Sharpe":round(m.get("Sharpe",np.nan), 2),
                "Exc":   round(m.get("Exc",   np.nan), 1),
                "Vol":   round(m.get("Vol",   np.nan), 1),
                "MDD":   round(m.get("MDD",   np.nan), 1),
                "IC":    round(m.get("IC",    np.nan), 3),
                "AvgN":  round(m.get("avg_n", np.nan), 1),
            })

    result = pd.DataFrame(rows_out)
    out_path = OUTPUT_DIR_LOCAL / "table10_majority_cohort_monthly.csv"
    result.to_csv(out_path, index=False)
    print(f"\nSaved: {out_path}")


if __name__ == "__main__":
    main()
