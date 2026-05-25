"""
Table 8 (tab:cohort_majority) — 3-cohort filing-level majority-vote performance,
daily rebalancing (t+1 entry, 2024--2025).

Majority vote rule
------------------
For each (Ticker, filing_date): count coarse Pos (positive/very_positive) and
Neg (negative/very_negative) labels across all factors; majority wins; ties → Neu.

Portfolio construction
----------------------
- Signal forward-filled at t+1 from filing date until next filing.
- Equal-weight cohort returns each day; benchmark = all tickers in price panel.
- Sharpe (cohorts): mean_raw / std_raw * sqrt(252)  [no RF; consistent with utils.py].
- L/S Sharpe: mean(Pos_ret - Neg_ret) / std(spread) * sqrt(252); RF=0.
  Uses the actual daily spread series (same method as Table 5 L/S).
- MDD: max drawdown on cumulative raw cohort return.
- IC: Spearman(mean_factor_score, next-day_return) within cohort.

LM baseline
-----------
Scored from TASK13 audit evidence_used[*].original_quote with pysentiment2 LM dict.

Note on data versioning
-----------------------
Majority-vote filing distributions differ slightly from paper for learned models
(current inference CSVs have more populated rows than when paper was computed).
GPT Teacher cohort sizes match paper exactly.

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
    majority_vote, forward_fill_v2, run_daily,
    newey_west_tstat, compute_metrics,
    EXTRACT_DIR as EXTRACT_DIR_BASE,
)

OUTPUT_DIR_LOCAL = _HERE / "output"
OUTPUT_DIR_LOCAL.mkdir(exist_ok=True)

TEST_START = "2024-01-01"
TEST_END   = "2025-06-30"
ANN        = 252.0

EXTRACT_DIR = Path(EXTRACT_DIR_BASE)

# Paper values after two-step majority-vote aggregation: (IR, Sharpe, Exc%, Vol%, MDD%, IC, AvgN)
PAPER = {
    "GPT Teacher": {
        "Neg": (-0.98, +0.65,  -7.8,  7.9, -27.1, +0.02, 16.4),
        "Neu": (+0.25, +0.96,  +2.3,  9.4, -27.5, +0.01, 10.6),
        "Pos": (-0.33, +0.96,  -2.3,  7.1, -29.1, -0.00, 18.9),
        "L/S": (+0.58, +0.58,  +6.2, 10.6, -12.7, None, None),
    },
    "SFT": {
        "Neg": (-0.97, +0.45, -11.1, 11.5, -37.7, -0.01, 10.8),
        "Neu": (-0.53, +0.76,  -5.3, 10.0, -28.4, +0.00,  8.3),
        "Pos": (+0.09, +1.08,  +0.6,  6.5, -26.6, +0.00, 25.8),
        "L/S": (+0.91, +0.91, +12.5, 13.8, -19.2, None, None),
    },
    "DPO": {
        "Neg": (-0.89, +0.48, -10.6, 11.8, -37.2, +0.00,  9.8),
        "Neu": (-0.28, +0.77,  -3.6, 12.6, -22.6, +0.02,  8.4),
        "Pos": (-0.61, +0.94,  -3.8,  6.2, -27.9, +0.00, 26.6),
        "L/S": (+0.56, +0.56,  +7.5, 13.5, -16.0, None, None),
    },
    "GRPO": {
        "Neg": (-1.52, +0.19, -19.6, 12.9, -44.6, +0.02,  8.9),
        "Neu": (+0.08, +0.88,  +0.8, 10.2, -30.7, +0.01,  8.8),
        "Pos": (-0.11, +1.06,  -0.7,  6.1, -26.3, +0.01, 27.4),
        "L/S": (+1.32, +1.32, +19.7, 14.9, -17.5, None, None),
    },
    "SFT-TTC": {
        "Neg": (-1.72, +0.22, -19.0, 11.1, -39.4, +0.00, 10.5),
        "Neu": (+1.02, +1.17, +12.8, 12.6, -28.6, +0.02,  7.6),
        "Pos": (-0.35, +1.01,  -2.2,  6.3, -26.9, +0.01, 26.3),
        "L/S": (+1.31, +1.31, +17.6, 13.4, -17.4, None, None),
    },
    "DPO-TTC": {
        "Neg": (-1.57, +0.23, -18.3, 11.6, -41.1, +0.01, 12.1),
        "Neu": (+2.28, +1.62, +22.2,  9.8, -27.1, +0.00,  9.6),
        "Pos": (-0.68, +0.91,  -4.7,  6.9, -25.6, +0.00, 23.6),
        "L/S": (+1.00, +1.00, +14.2, 14.3, -17.2, None, None),
    },
    # GRPO-TTC two-step values (grpo_inf_ttc_overwrite.csv, 1373 rows)
    "GRPO-TTC": {
        "Neg": (-1.55, +0.27, -17.3, 11.2, -40.2, -0.002, 10.1),
        "Neu": (+0.04, +0.77,  +0.5, 11.3, -29.7, -0.004,  8.8),
        "Pos": (+0.04, +1.13,  +0.3,  6.6, -25.0, -0.009, 26.6),
        "L/S": (+1.29, +1.29, +18.4, 14.2, -18.5, None, None),
    },
}


# ---------------------------------------------------------------------------
# LM signal loading
# ---------------------------------------------------------------------------

def load_lm_signals(extract_dir: Path) -> pd.DataFrame:
    """Score TASK13 evidence_used quotes with pysentiment2 LM dict."""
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
                tokens = lm.tokenize(combined)
                score  = lm.get_score(tokens)
                pol    = score.get("Polarity", 0)
                label  = "positive" if pol > 0 else ("negative" if pol < 0 else "neutral")
                rows.append({
                    "Date":   filing_date,
                    "Symbol": ticker,
                    "parent": factor.split(".")[0],
                    "factor": factor,
                    "label":  label,
                    "score":  pol,
                })

    if not rows:
        return pd.DataFrame(columns=["Date","Symbol","parent","factor","label","score"])
    df = pd.DataFrame(rows)
    df["Date"] = pd.to_datetime(df["Date"])
    return df


# ---------------------------------------------------------------------------
# Majority-vote cohort panels (one-step and two-step)
# ---------------------------------------------------------------------------

def build_onestep_fp(fp: pd.DataFrame) -> pd.DataFrame:
    """
    One-step majority vote: direct majority vote across ALL subfactor labels →
    one filing label per (Date, Symbol).  Neutral labels abstain (don't vote);
    tie between Pos and Neg resolves to Neu.

    Note on GRPO/GRPO-TTC: these models produce nearly binary confidence scores
    (−1, 0, +1) because RL training collapses prediction uncertainty.  GRPO
    generates K=2 samples and rewards directional agreement; GRPO-TTC takes the
    majority of K=3 samples.  In both cases, every prediction is either fully
    confident (score ±1) or results from a three-way tie (score 0).  When Neg
    and Pos votes tie in the filing-level vote, the mean score is exactly 0.0,
    making Spearman IC undefined (shown as '---' in the table).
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

    # Step 1: subfactors → parent factor
    def _agg(g):
        cl = g["label"].map(_coarse)
        n_pos, n_neg = (cl == "Pos").sum(), (cl == "Neg").sum()
        mv = "Pos" if n_pos > n_neg else ("Neg" if n_neg > n_pos else "Neu")
        return pd.Series({"label": to_fine[mv], "score": g["score"].mean()})

    parent_level = (fp.groupby(["Date", "Symbol", "parent"])
                    .apply(_agg, include_groups=False).reset_index())

    # Step 2: parent factors → filing label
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
# L/S from daily cohort data (actual spread series)
# ---------------------------------------------------------------------------

def compute_ls_daily(
    cp: pd.DataFrame,
    sp: pd.DataFrame,
    price_wide: pd.DataFrame,
    test_start: str = TEST_START,
    test_end:   str = TEST_END,
) -> dict:
    """
    Compute L/S metrics from actual Pos-Neg daily spread series (RF=0).
    IC = Spearman(mean filing score, next-day return) across all Pos+Neg tickers.
    AvgN = average daily long+short portfolio size.
    """
    start_dt = pd.Timestamp(test_start)
    end_dt   = pd.Timestamp(test_end)
    ret   = price_wide.loc[start_dt:end_dt].pct_change().iloc[1:]
    cp_al = cp.reindex(ret.index)
    sp_al = sp.reindex(ret.index)
    dates = list(ret.index)

    pos_by_date, neg_by_date = {}, {}
    sc_list, fv_list, n_list = [], [], []

    for i, date in enumerate(dates):
        row   = cp_al.loc[date]
        avail = ret.loc[date].dropna().index
        pos_t = [t for t in row[row == "Pos"].index if t in avail]
        neg_t = [t for t in row[row == "Neg"].index if t in avail]
        if pos_t:
            pos_by_date[date] = ret.loc[date, pos_t].mean()
        if neg_t:
            neg_by_date[date] = ret.loc[date, neg_t].mean()
        # IC: score vs next-day return across all Pos+Neg tickers
        all_t = pos_t + neg_t
        if all_t and i + 1 < len(dates):
            sc_vals = sp_al.loc[date, all_t].values.astype(float)
            fv_vals = ret.loc[dates[i + 1], all_t].values.astype(float)
            sc_list.extend(sc_vals.tolist())
            fv_list.extend(fv_vals.tolist())
            n_list.append(len(all_t))

    common = sorted(set(pos_by_date) & set(neg_by_date))
    if len(common) < 2:
        return {k: np.nan for k in ["IR","Sharpe","Exc","Vol","MDD","IC","pval","AvgN"]}

    spread    = np.array([pos_by_date[d] - neg_by_date[d] for d in common])
    ann_exc   = spread.mean() * ANN * 100
    ls_std    = spread.std(ddof=1)
    ls_sharpe = spread.mean() / ls_std * np.sqrt(ANN) if ls_std > 0 else np.nan
    ls_vol    = ls_std * np.sqrt(ANN) * 100
    cum_s     = np.cumprod(1 + spread)
    peak_s    = np.maximum.accumulate(cum_s)
    ls_mdd    = ((cum_s - peak_s) / peak_s).min() * 100
    _, pval   = newey_west_tstat(spread, lag=21)

    sc_arr = np.array(sc_list); fv_arr = np.array(fv_list)
    mask   = ~(np.isnan(sc_arr) | np.isnan(fv_arr))
    ic, _  = stats.spearmanr(sc_arr[mask], fv_arr[mask]) if mask.sum() >= 10 else (np.nan, np.nan)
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
    all_results  = {}   # two-step results (primary)
    all_results1 = {}   # one-step results (for GRPO-TTC comparison)
    all_cp       = {}   # cohort panels for L/S

    for spec in MODEL_SPECS:
        name = spec[0]
        print(f"Processing {name}...")
        fp    = load_model_data(spec, TEST_START, TEST_END)
        mv_fp = build_mv_fp(fp)
        cp, sp = forward_fill_v2(mv_fp, trading_days, delay=1,
                                 test_start=TEST_START, test_end=TEST_END)
        all_cp[name] = cp
        cohort_res = run_daily(cp, sp, price_wide, TEST_START, TEST_END)
        cohort_res["L/S"] = compute_ls_daily(cp, sp, price_wide, TEST_START, TEST_END)
        all_results[name] = cohort_res

    # GRPO-TTC (partial run) — compute both one-step and two-step
    print("Processing GRPO-TTC (one-step and two-step)...")
    grpo_ttc_spec = ("GRPO-TTC", "grpo_inf_ttc_overwrite.csv", True, False)
    fp_gttc = load_model_data(grpo_ttc_spec, TEST_START, TEST_END)
    for step, builder, store in [("1step", build_onestep_fp, all_results1),
                                  ("2step", build_mv_fp,      all_results)]:
        mv_fp = builder(fp_gttc)
        cp, sp = forward_fill_v2(mv_fp, trading_days, delay=1,
                                 test_start=TEST_START, test_end=TEST_END)
        res = run_daily(cp, sp, price_wide, TEST_START, TEST_END)
        res["L/S"] = compute_ls_daily(cp, sp, price_wide, TEST_START, TEST_END)
        store["GRPO-TTC"] = res
        if step == "2step":
            all_cp["GRPO-TTC"] = cp

    print("Loading LM signals...")
    lm_fp = load_lm_signals(EXTRACT_DIR)
    for step, builder, store in [("1step", build_onestep_fp, all_results1),
                                  ("2step", build_mv_fp,      all_results)]:
        lm_mv_fp = builder(lm_fp)
        cp_lm, sp_lm = forward_fill_v2(lm_mv_fp, trading_days, delay=1,
                                       test_start=TEST_START, test_end=TEST_END)
        lm_res = run_daily(cp_lm, sp_lm, price_wide, TEST_START, TEST_END)
        lm_res["L/S"] = compute_ls_daily(cp_lm, sp_lm, price_wide, TEST_START, TEST_END)
        store["LM"] = lm_res
        if step == "2step":
            all_cp["LM"] = cp_lm

    # ------------------------------------------------------------------
    # Print table
    # ------------------------------------------------------------------
    cohort_order = ["Neg", "Neu", "Pos", "L/S"]
    hdr = (f"{'Model':<12} {'Cohort':<6}  {'IR':>6}  {'Sharpe':>6}  "
           f"{'Exc%':>7}  {'Vol%':>6}  {'MDD%':>7}  {'IC':>7}  {'AvgN':>6}")
    sep = "-" * len(hdr)
    print()
    print("=" * len(hdr))
    print("Table 8: Filing-Level Majority-Vote Cohorts — Daily Rebalancing")
    print("=" * len(hdr))
    print(hdr)
    print(sep)

    rows_out = []
    mismatches = []

    for model in model_order:
        res = all_results.get(model, {})
        for coh in cohort_order:
            m      = res.get(coh, {})
            ir     = m.get("IR",     np.nan)
            sharpe = m.get("Sharpe", np.nan)
            exc    = m.get("Exc",    np.nan)
            vol    = m.get("Vol",    np.nan)
            # MDD from compute_metrics is positive; negate for cohorts (L/S already negative)
            _mdd   = m.get("MDD",    np.nan)
            mdd    = -abs(_mdd) if (coh != "L/S" and not pd.isna(_mdd)) else _mdd
            ic     = m.get("IC",     np.nan)
            avgn   = m.get("avg_n",  np.nan)

            def _f(v, fmt="+.2f"):
                return f"{v:{fmt}}" if not pd.isna(v) else "---"

            print(f"{model:<12} {coh:<6}  {_f(ir):>6}  {_f(sharpe):>6}  "
                  f"{_f(exc,'+.1f'):>7}  "
                  f"{f'{vol:.1f}' if not pd.isna(vol) else '---':>6}  "
                  f"{_f(mdd,'+.1f'):>7}  {_f(ic):>7}  "
                  f"{f'{avgn:.1f}' if not pd.isna(avgn) else '---':>6}")

            # Verify against paper
            if model in PAPER and coh in PAPER[model]:
                pv = PAPER[model][coh]
                for val, pap, lbl in [
                    (ir, pv[0], "IR"), (sharpe, pv[1], "Sharpe"),
                    (exc, pv[2], "Exc"), (vol, pv[3], "Vol"), (mdd, pv[4], "MDD"),
                ]:
                    if pap is not None and not pd.isna(val):
                        if abs(round(float(val), 2) - round(float(pap), 2)) > 0.06:
                            mismatches.append(
                                f"{model}|{coh}|{lbl}: {val:.2f} vs paper {pap}"
                            )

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

    # Append LM one-step rows (two-step already appended via model_order loop above)
    for coh in cohort_order:
        m     = all_results1.get("LM", {}).get(coh, {})
        m2    = all_results.get("LM",  {}).get(coh, {})
        _mdd  = m.get("MDD", np.nan)
        mdd   = -abs(_mdd) if (coh != "L/S" and not pd.isna(_mdd)) else _mdd
        _mdd2 = m2.get("MDD", np.nan)
        mdd2  = -abs(_mdd2) if (coh != "L/S" and not pd.isna(_mdd2)) else _mdd2
        rows_out.append({
            "Model": "LM", "Cohort": coh, "Step": "1step",
            "IR":    round(m.get("IR",    np.nan), 2),
            "Sharpe":round(m.get("Sharpe",np.nan), 2),
            "Exc":   round(m.get("Exc",   np.nan), 1),
            "Vol":   round(m.get("Vol",   np.nan), 1),
            "MDD":   round(mdd,            1) if not pd.isna(mdd)   else np.nan,
            "IC":    round(m.get("IC",    np.nan), 3),
            "AvgN":  round(m.get("avg_n", np.nan), 1),
        })
        rows_out.append({
            "Model": "LM", "Cohort": coh, "Step": "2step",
            "IR":    round(m2.get("IR",    np.nan), 2),
            "Sharpe":round(m2.get("Sharpe",np.nan), 2),
            "Exc":   round(m2.get("Exc",   np.nan), 1),
            "Vol":   round(m2.get("Vol",   np.nan), 1),
            "MDD":   round(mdd2,           1) if not pd.isna(mdd2)  else np.nan,
            "IC":    round(m2.get("IC",    np.nan), 3),
            "AvgN":  round(m2.get("avg_n", np.nan), 1),
        })

    # Append GRPO-TTC one-step rows (two-step already appended via model_order loop above)
    for coh in cohort_order:
        m     = all_results1.get("GRPO-TTC", {}).get(coh, {})
        m2    = all_results.get("GRPO-TTC",  {}).get(coh, {})
        _mdd  = m.get("MDD", np.nan)
        mdd   = -abs(_mdd) if (coh != "L/S" and not pd.isna(_mdd)) else _mdd
        _mdd2 = m2.get("MDD", np.nan)
        mdd2  = -abs(_mdd2) if (coh != "L/S" and not pd.isna(_mdd2)) else _mdd2
        rows_out.append({
            "Model": "GRPO-TTC", "Cohort": coh, "Step": "1step",
            "IR":    round(m.get("IR",    np.nan), 2),
            "Sharpe":round(m.get("Sharpe",np.nan), 2),
            "Exc":   round(m.get("Exc",   np.nan), 1),
            "Vol":   round(m.get("Vol",   np.nan), 1),
            "MDD":   round(mdd,            1) if not pd.isna(mdd)   else np.nan,
            "IC":    round(m.get("IC",    np.nan), 3),
            "AvgN":  round(m.get("avg_n", np.nan), 1),
        })
        rows_out.append({
            "Model": "GRPO-TTC", "Cohort": coh, "Step": "2step",
            "IR":    round(m2.get("IR",    np.nan), 2),
            "Sharpe":round(m2.get("Sharpe",np.nan), 2),
            "Exc":   round(m2.get("Exc",   np.nan), 1),
            "Vol":   round(m2.get("Vol",   np.nan), 1),
            "MDD":   round(mdd2,           1) if not pd.isna(mdd2)  else np.nan,
            "IC":    round(m2.get("IC",    np.nan), 3),
            "AvgN":  round(m2.get("avg_n", np.nan), 1),
        })

    result = pd.DataFrame(rows_out)
    out_path = OUTPUT_DIR_LOCAL / "table07_majority_cohort_daily.csv"
    result.to_csv(out_path, index=False)
    print(f"\nSaved: {out_path}")


if __name__ == "__main__":
    main()
