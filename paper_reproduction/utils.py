"""
utils.py — Shared utilities for RAFE paper table replication.

All functions are fully implemented and ready to use.
"""

import os
import json
import warnings
from datetime import datetime, timedelta

import numpy as np
import pandas as pd
from scipy import stats

# ---------------------------------------------------------------------------
# Path constants (relative to this file's location)
# ---------------------------------------------------------------------------
_HERE = os.path.dirname(os.path.abspath(__file__))
_LEGACY_DATA_DIR = os.path.join(os.path.dirname(_HERE), "data")
_PACKAGE_DATA_DIR = os.path.join(_HERE, "data")
_ENV_DATA_DIR = os.getenv("RAFE_DATA_DIR")
DATA_DIR = (
    _ENV_DATA_DIR
    if _ENV_DATA_DIR
    else (_PACKAGE_DATA_DIR if os.path.isdir(_PACKAGE_DATA_DIR) else _LEGACY_DATA_DIR)
)
EXTRACT_DIR = os.path.join(DATA_DIR, "Extract")
OUTPUT_DIR = os.path.join(_HERE, "output")

os.makedirs(OUTPUT_DIR, exist_ok=True)

# ---------------------------------------------------------------------------
# Static metadata
# ---------------------------------------------------------------------------
PARENT_FACTORS = [
    "tech_infra_platforms",
    "ai_infrastructure_cycle",
    "product_platform_evolution",
    "pricing_and_margin_power",
    "capital_intensity_and_cycle",
    "m_and_a_and_corpdev",
    "structural_risks_tech",
    "go_to_market_and_distribution",
    "competitive_dynamics_and_substitution",
    "security_privacy_and_resilience",
    "regulatory_legal_and_antitrust",
    "data_moat_and_ecosystem_gravity",
    "financial_quality_and_balance_sheet",
    "management_quality_and_incentives",
]

# (display_name, csv_filename_or_None, use_votes, is_gpt_teacher)
MODEL_SPECS = [
    ("GPT Teacher",    None,               False, True),
    ("SFT",           "sft_inf.csv",       False, False),
    ("DPO",           "dpo_inf.csv",       False, False),
    ("GRPO",          "grpo_inf.csv",      False, False),
    ("SFT-TTC",       "sft_inf_ttc.csv",   True,  False),
    ("DPO-TTC",       "dpo_inf_ttc.csv",   True,  False),
]

ORDINAL = {
    "very_negative": -2,
    "negative": -1,
    "neutral": 0,
    "positive": 1,
    "very_positive": 2,
}

# ---------------------------------------------------------------------------
# Label helpers
# ---------------------------------------------------------------------------

def coarse(label: str) -> str:
    """Map fine-grained label to Neg / Neu / Pos."""
    if label in ("very_negative", "negative"):
        return "Neg"
    if label in ("very_positive", "positive"):
        return "Pos"
    return "Neu"


def majority_vote(labels_series: pd.Series) -> str:
    """
    Filing-level majority vote across all subfactor labels.
    Count Neg and Pos coarse labels; majority wins; ties → Neu.
    """
    coarse_labels = labels_series.map(coarse)
    neg_count = (coarse_labels == "Neg").sum()
    pos_count = (coarse_labels == "Pos").sum()
    if pos_count > neg_count:
        return "Pos"
    if neg_count > pos_count:
        return "Neg"
    return "Neu"


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def load_inference_csv(path: str, use_votes: bool = False) -> pd.DataFrame:
    """
    Load a model inference CSV and return rows with columns:
        Date (datetime), Symbol (str), parent (str), label (str), score (float)

    When use_votes=True the confidence is derived from the Votes column:
        confidence = votes[winning_label] / total_votes
    Rows where Signal is NaN or empty are dropped.
    """
    df = pd.read_csv(path)
    df["Date"] = pd.to_datetime(df["Date"])
    df = df.rename(columns={"Factor": "factor"})

    # Drop rows with no signal
    df = df.dropna(subset=["Signal"])
    df = df[df["Signal"].str.strip() != ""]

    if use_votes:
        # Recompute confidence from Votes JSON
        def _conf_from_votes(row):
            try:
                v = json.loads(row["Votes"])
                if not v:
                    return np.nan
                total = sum(v.values())
                winning = row["Signal"]
                return v.get(winning, 0) / total if total > 0 else np.nan
            except Exception:
                return np.nan

        df["Confidence"] = df.apply(_conf_from_votes, axis=1)
        df = df.dropna(subset=["Confidence"])

    df["label"] = df["Signal"].str.strip()
    df["conf"] = pd.to_numeric(df["Confidence"], errors="coerce")
    df = df.dropna(subset=["conf"])

    df["ord"] = df["label"].map(ORDINAL)
    df = df.dropna(subset=["ord"])
    df["score"] = df["ord"] * df["conf"]

    df["parent"] = df["factor"].str.split(".").str[0]

    return df[["Date", "Symbol", "parent", "factor", "label", "score"]].copy()


def load_gpt_teacher(
    extract_dir: str,
    start: str = "2024-01-01",
    end: str = "2025-12-31",
) -> pd.DataFrame:
    """
    Load GPT teacher labels from Extract/ JSONs.
    Returns DataFrame with columns:
        Date (datetime), Symbol (str), parent (str), factor (str),
        label (str), score (float)

    Only TASK13_AUDIT files within [start, end] date range are loaded.
    Date is parsed from filename: TICKER_MM-DD-YYYY_FORM_TASK13_AUDIT.json
    """
    start_dt = pd.Timestamp(start)
    end_dt = pd.Timestamp(end)

    rows = []
    for ticker_dir in sorted(os.listdir(extract_dir)):
        full_ticker = os.path.join(extract_dir, ticker_dir)
        if not os.path.isdir(full_ticker):
            continue
        ticker = ticker_dir  # directory name is ticker

        for fname in os.listdir(full_ticker):
            if "TASK13_AUDIT" not in fname:
                continue
            parts = fname.split("_")
            if len(parts) < 3:
                continue
            date_str = parts[1]  # MM-DD-YYYY
            try:
                m, d, y = date_str.split("-")
                filing_date = pd.Timestamp(f"{y}-{m}-{d}")
            except Exception:
                continue

            if filing_date < start_dt or filing_date > end_dt:
                continue

            fpath = os.path.join(full_ticker, fname)
            try:
                with open(fpath, "r", encoding="utf-8") as f:
                    data = json.load(f)
            except Exception:
                continue

            fa = data.get("factor_audits", [])
            for item in fa:
                factor = item.get("factor", "")
                ar = item.get("audit_result", {})
                lbl = ar.get("sentiment_label", "")
                conf = ar.get("confidence_score", np.nan)

                if not lbl or lbl not in ORDINAL:
                    continue
                try:
                    conf = float(conf)
                except Exception:
                    continue

                parent = factor.split(".")[0]
                score = ORDINAL[lbl] * conf

                rows.append(
                    {
                        "Date": filing_date,
                        "Symbol": ticker,
                        "parent": parent,
                        "factor": factor,
                        "label": lbl,
                        "score": score,
                    }
                )

    if not rows:
        return pd.DataFrame(
            columns=["Date", "Symbol", "parent", "factor", "label", "score"]
        )

    df = pd.DataFrame(rows)
    df["Date"] = pd.to_datetime(df["Date"])
    return df


def load_price_panel(path: str):
    """
    Load price panel CSV (Date, Ticker, Adj Close) and return:
        (price_wide, trading_days)
    where price_wide is a DataFrame indexed by Date with Ticker columns,
    and trading_days is a sorted list of pd.Timestamp.
    """
    df = pd.read_csv(path)
    df["Date"] = pd.to_datetime(df["Date"])
    price_wide = df.pivot(index="Date", columns="Ticker", values="Adj Close")
    price_wide = price_wide.sort_index()
    trading_days = list(price_wide.index)
    return price_wide, trading_days


# ---------------------------------------------------------------------------
# Calendar utilities
# ---------------------------------------------------------------------------

def first_trading_days(cal: list, start: str, end: str) -> list:
    """
    Return the first trading day of each calendar month within [start, end].
    cal is a list of pd.Timestamp (sorted trading days).
    """
    start_dt = pd.Timestamp(start)
    end_dt = pd.Timestamp(end)

    cal_arr = pd.DatetimeIndex(cal)
    cal_arr = cal_arr[(cal_arr >= start_dt) & (cal_arr <= end_dt)]

    result = []
    seen_months = set()
    for d in cal_arr:
        key = (d.year, d.month)
        if key not in seen_months:
            seen_months.add(key)
            result.append(d)

    return sorted(result)


# ---------------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------------

def newey_west_tstat(x: np.ndarray, lag: int):
    """
    Newey-West t-statistic and two-sided p-value for H0: mean(x) = 0.
    Uses Bartlett kernel with given lag.
    Returns (t_stat, p_value).
    """
    x = np.asarray(x, dtype=float)
    x = x[~np.isnan(x)]
    n = len(x)
    if n < 2:
        return (np.nan, np.nan)

    mu = x.mean()
    demeaned = x - mu

    # Newey-West variance estimate
    gamma0 = np.dot(demeaned, demeaned) / n
    nw_var = gamma0
    for l in range(1, lag + 1):
        w = 1.0 - l / (lag + 1.0)
        gamma_l = np.dot(demeaned[l:], demeaned[:-l]) / n
        nw_var += 2.0 * w * gamma_l

    if nw_var <= 0:
        return (np.nan, np.nan)

    se = np.sqrt(nw_var / n)
    t = mu / se
    p = 2.0 * (1.0 - stats.t.cdf(abs(t), df=n - 1))
    return (float(t), float(p))


def compute_metrics(
    exc: np.ndarray,
    raw: np.ndarray,
    sv: np.ndarray,
    fv: np.ndarray,
    avg_n: float,
    ann_factor: float,
    nw_lag: int,
) -> dict:
    """
    Compute portfolio metrics from arrays of period returns.

    Parameters
    ----------
    exc      : excess returns (cohort - benchmark) per period
    raw      : raw cohort returns per period
    sv       : score values (S = ordinal × confidence) for IC
    fv       : forward returns for IC
    avg_n    : average number of stocks in cohort
    ann_factor: 252 for daily, 12 for monthly
    nw_lag   : Newey-West lag (21 for daily, 1 for monthly)

    Returns dict with keys:
        Sharpe, MDD, IR, Exc (%), Vol (%), IC, pval, avg_n
    """
    exc = np.asarray(exc, dtype=float)
    raw = np.asarray(raw, dtype=float)

    # Sharpe
    std_raw = np.std(raw, ddof=1)
    sharpe = (np.mean(raw) / std_raw * np.sqrt(ann_factor)) if std_raw > 0 else np.nan

    # MDD on cumulative raw return
    cum = np.cumprod(1.0 + raw)
    running_max = np.maximum.accumulate(cum)
    drawdowns = (running_max - cum) / running_max
    mdd = float(np.max(drawdowns)) * 100.0 if len(drawdowns) > 0 else np.nan

    # IR = annualised(excess / std_excess)
    std_exc = np.std(exc, ddof=1)
    ir = (np.mean(exc) / std_exc * np.sqrt(ann_factor)) if std_exc > 0 else np.nan

    # Exc and Vol
    exc_pct = np.mean(exc) * ann_factor * 100.0
    vol_pct = std_exc * np.sqrt(ann_factor) * 100.0

    # IC: Spearman(score, forward_return) within cohort
    sv = np.asarray(sv, dtype=float)
    fv = np.asarray(fv, dtype=float)
    mask = ~np.isnan(sv) & ~np.isnan(fv)
    if mask.sum() > 2:
        ic, _ = stats.spearmanr(sv[mask], fv[mask])
    else:
        ic = np.nan

    # Newey-West p-value on excess returns
    _, pval = newey_west_tstat(exc, nw_lag)

    return {
        "Sharpe": round(sharpe, 3) if not np.isnan(sharpe) else np.nan,
        "MDD": round(mdd, 2) if not np.isnan(mdd) else np.nan,
        "IR": round(ir, 3) if not np.isnan(ir) else np.nan,
        "Exc": round(exc_pct, 2) if not np.isnan(exc_pct) else np.nan,
        "Vol": round(vol_pct, 2) if not np.isnan(vol_pct) else np.nan,
        "IC": round(ic, 4) if not np.isnan(ic) else np.nan,
        "pval": round(pval, 4) if not np.isnan(pval) else np.nan,
        "avg_n": round(avg_n, 1),
    }


# ---------------------------------------------------------------------------
# Forward-fill signal panels
# ---------------------------------------------------------------------------

def forward_fill(
    fp: pd.DataFrame,
    trading_days: list,
    delay: int = 0,
    test_start: str = "2024-01-01",
    test_end: str = "2025-12-31",
) -> tuple:
    """
    Forward-fill filing signals onto the trading calendar.

    Parameters
    ----------
    fp           : DataFrame with columns [Date, Symbol, label, score]
                   (one row per filing × factor; aggregated to one row
                   per filing date × Symbol by the caller)
    trading_days : sorted list of pd.Timestamp
    delay        : trading-day delay (1 for t+1 entry)
    test_start   : first date to include
    test_end     : last date to include

    Returns
    -------
    (cohort_panel, score_panel)
    Both are DataFrames indexed by trading day, columns = Symbol.
    cohort_panel contains coarse label (Neg/Neu/Pos or NaN if no signal).
    score_panel  contains score S.
    """
    start_dt = pd.Timestamp(test_start)
    end_dt = pd.Timestamp(test_end)

    cal = pd.DatetimeIndex(
        [d for d in trading_days if start_dt <= d <= end_dt]
    )

    # Aggregate to one row per (Date, Symbol) by taking mean score and mode label
    fp = fp.copy()
    fp["Date"] = pd.to_datetime(fp["Date"])

    def _agg(g):
        lbl_mode = g["label"].mode()
        lbl = lbl_mode.iloc[0] if len(lbl_mode) > 0 else np.nan
        sc = g["score"].mean()
        return pd.Series({"label": lbl, "score": sc})

    agg = fp.groupby(["Date", "Symbol"]).apply(_agg, include_groups=False).reset_index()

    symbols = sorted(agg["Symbol"].unique())

    cohort_wide = pd.DataFrame(index=cal, columns=symbols, dtype=object)
    score_wide = pd.DataFrame(index=cal, columns=symbols, dtype=float)

    for sym in symbols:
        sym_df = agg[agg["Symbol"] == sym].sort_values("Date")
        # Map each filing to its entry date (first trading day >= filing + delay)
        for _, row in sym_df.iterrows():
            filing_date = row["Date"]
            # Find the entry trading day
            if delay == 0:
                entry_candidates = cal[cal >= filing_date]
            else:
                # delay=1: skip to NEXT trading day after filing date
                after = cal[cal > filing_date]
                if len(after) == 0:
                    continue
                idx = 0
                # find delay-th trading day after filing
                entry_idx = after[min(delay - 1, len(after) - 1)]
                entry_candidates = cal[cal >= entry_idx]

            if len(entry_candidates) == 0:
                continue
            entry_day = entry_candidates[0]

            # Fill from entry_day onward (forward fill = hold until next filing)
            fill_mask = cal >= entry_day
            cohort_wide.loc[fill_mask, sym] = coarse(row["label"])
            score_wide.loc[fill_mask, sym] = row["score"]

        # After all filings, forward fill handles the hold automatically
        # (we already set from each entry date onward; later filings overwrite)

    return cohort_wide, score_wide


def forward_fill_v2(
    fp: pd.DataFrame,
    trading_days: list,
    delay: int = 1,
    test_start: str = "2024-01-01",
    test_end: str = "2025-12-31",
) -> tuple:
    """
    More efficient forward-fill using pivot + ffill.

    fp must have columns: Date, Symbol, label, score
    Aggregates to one signal per (Date, Symbol) before filling.

    Returns (cohort_panel, score_panel) indexed by trading days in range.
    """
    start_dt = pd.Timestamp(test_start)
    end_dt = pd.Timestamp(test_end)
    fp = fp.copy()
    fp["Date"] = pd.to_datetime(fp["Date"])

    # Aggregate multiple factor rows to one row per filing date × symbol
    def _agg(g):
        lbl_counts = g["label"].value_counts()
        lbl = lbl_counts.index[0] if len(lbl_counts) > 0 else "neutral"
        sc = g["score"].mean()
        return pd.Series({"label": lbl, "score": sc})

    agg = fp.groupby(["Date", "Symbol"]).apply(_agg, include_groups=False).reset_index()

    cal = pd.DatetimeIndex(
        [d for d in trading_days if start_dt <= d <= end_dt]
    )
    cal_df = pd.DataFrame(index=cal)

    symbols = sorted(agg["Symbol"].unique())

    # Build wide label and score DataFrames on trading calendar
    # Step 1: place signals on the calendar at their original filing dates
    label_raw = agg.pivot(index="Date", columns="Symbol", values="label")
    score_raw = agg.pivot(index="Date", columns="Symbol", values="score")

    # Reindex onto trading calendar (NaN for non-filing days)
    label_cal = label_raw.reindex(cal)
    score_cal = score_raw.reindex(cal)

    if delay > 0:
        # Shift labels forward by `delay` trading days (signal activates at t+delay)
        label_cal = label_cal.shift(delay)
        score_cal = score_cal.shift(delay)

    # Forward fill to hold signal until next filing
    label_ffill = label_cal.ffill()
    score_ffill = score_cal.ffill()

    # Map labels to coarse
    cohort_panel = label_ffill.map(
        lambda x: coarse(x) if isinstance(x, str) else np.nan
    )
    score_panel = score_ffill.astype(float)

    return cohort_panel, score_panel


# ---------------------------------------------------------------------------
# Daily portfolio engine
# ---------------------------------------------------------------------------

def run_daily(
    cp: pd.DataFrame,
    sp: pd.DataFrame,
    price_wide: pd.DataFrame,
    test_start: str = "2024-01-01",
    test_end: str = "2025-12-31",
) -> dict:
    """
    Compute equal-weight cohort metrics under daily rebalancing (t+1 entry).

    Parameters
    ----------
    cp         : cohort_panel from forward_fill_v2 (Date × Symbol → Neg/Neu/Pos/NaN)
    sp         : score_panel from forward_fill_v2 (Date × Symbol → float)
    price_wide : (Date × Ticker) Adj Close panel (full range)

    Returns dict: {cohort_str: metrics_dict}
    """
    start_dt = pd.Timestamp(test_start)
    end_dt = pd.Timestamp(test_end)

    # Compute daily returns from price panel
    price_sub = price_wide.loc[start_dt:end_dt]
    ret = price_sub.pct_change().iloc[1:]  # drop first NaN row

    # Align cp and sp to return dates
    cp_aligned = cp.reindex(ret.index)
    sp_aligned = sp.reindex(ret.index)

    cohorts = ["Neg", "Neu", "Pos"]
    results = {}

    # Benchmark: equal-weight across all tickers with available return each day
    bench_ret = ret.mean(axis=1, skipna=True)

    for coh in cohorts:
        exc_list = []
        raw_list = []
        scores_list = []
        fwd_list = []
        n_list = []

        for i, date in enumerate(ret.index):
            if date not in cp_aligned.index:
                continue
            mask = cp_aligned.loc[date] == coh
            tickers_in_cohort = mask[mask].index.tolist()

            # Only keep tickers with non-NaN return
            available = ret.loc[date].dropna().index
            tickers_in_cohort = [t for t in tickers_in_cohort if t in available]

            if len(tickers_in_cohort) == 0:
                continue

            coh_ret = ret.loc[date, tickers_in_cohort].mean()
            b_ret = bench_ret.loc[date]
            exc = coh_ret - b_ret
            exc_list.append(exc)
            raw_list.append(coh_ret)
            n_list.append(len(tickers_in_cohort))

            # For IC: use score at date, forward return is next day's cohort return
            s_vals = sp_aligned.loc[date, tickers_in_cohort].values
            scores_list.extend(s_vals.tolist())
            if i + 1 < len(ret.index):
                next_date = ret.index[i + 1]
                fwd_vals = ret.loc[next_date, tickers_in_cohort].values
                fwd_list.extend(fwd_vals.tolist())
            else:
                fwd_list.extend([np.nan] * len(tickers_in_cohort))

        if len(exc_list) < 2:
            results[coh] = {
                k: np.nan
                for k in ["Sharpe", "MDD", "IR", "Exc", "Vol", "IC", "pval", "avg_n"]
            }
            continue

        metrics = compute_metrics(
            exc=np.array(exc_list),
            raw=np.array(raw_list),
            sv=np.array(scores_list),
            fv=np.array(fwd_list),
            avg_n=np.mean(n_list),
            ann_factor=252.0,
            nw_lag=21,
        )
        results[coh] = metrics

    return results


# ---------------------------------------------------------------------------
# Monthly portfolio engine
# ---------------------------------------------------------------------------

def run_monthly(
    cp: pd.DataFrame,
    sp: pd.DataFrame,
    price_wide: pd.DataFrame,
    trading_days: list,
    test_start: str = "2024-01-01",
    test_end: str = "2026-01-31",
) -> dict:
    """
    Compute equal-weight cohort metrics under monthly rebalancing.
    Enter at first trading day of each month; hold until next month's first day.
    24 periods (Jan 2024 through end of Jan 2026).

    Returns dict: {cohort_str: metrics_dict}
    """
    # Get first trading days in range
    ftds = first_trading_days(trading_days, test_start, test_end)
    if len(ftds) < 2:
        return {}

    cohorts = ["Neg", "Neu", "Pos"]
    results_raw = {c: {"exc": [], "raw": [], "sv": [], "fv": [], "n": []} for c in cohorts}

    for i in range(len(ftds) - 1):
        entry_day = ftds[i]
        exit_day = ftds[i + 1]

        # Cohort assignment: use signal on entry_day
        if entry_day not in cp.index:
            continue

        # Compute holding period return: product of daily returns from entry to exit
        price_sub = price_wide.loc[entry_day:exit_day]
        if len(price_sub) < 2:
            continue
        period_ret = (price_sub.iloc[-1] / price_sub.iloc[0]) - 1.0

        bench_ret = period_ret.mean(skipna=True)

        # Score at entry day
        if entry_day in sp.index:
            score_row = sp.loc[entry_day]
        else:
            score_row = pd.Series(np.nan, index=cp.columns)

        # Forward period return for IC: next period's return
        if i + 1 < len(ftds) - 1:
            next_entry = ftds[i + 1]
            next_exit = ftds[i + 2]
            price_next = price_wide.loc[next_entry:next_exit]
            if len(price_next) >= 2:
                fwd_period_ret = (price_next.iloc[-1] / price_next.iloc[0]) - 1.0
            else:
                fwd_period_ret = pd.Series(np.nan, index=period_ret.index)
        else:
            fwd_period_ret = pd.Series(np.nan, index=period_ret.index)

        cohort_row = cp.loc[entry_day]

        for coh in cohorts:
            mask = cohort_row == coh
            tickers_in_cohort = mask[mask].index.tolist()
            available = period_ret.dropna().index
            tickers_in_cohort = [t for t in tickers_in_cohort if t in available]

            if len(tickers_in_cohort) == 0:
                continue

            coh_ret = period_ret[tickers_in_cohort].mean()
            exc = coh_ret - bench_ret

            results_raw[coh]["exc"].append(exc)
            results_raw[coh]["raw"].append(coh_ret)
            results_raw[coh]["n"].append(len(tickers_in_cohort))

            sv = score_row[tickers_in_cohort].values.astype(float)
            fv = fwd_period_ret.reindex(tickers_in_cohort).values.astype(float)
            results_raw[coh]["sv"].extend(sv.tolist())
            results_raw[coh]["fv"].extend(fv.tolist())

    out = {}
    for coh in cohorts:
        r = results_raw[coh]
        if len(r["exc"]) < 2:
            out[coh] = {k: np.nan for k in ["Sharpe", "MDD", "IR", "Exc", "Vol", "IC", "pval", "avg_n"]}
            continue
        out[coh] = compute_metrics(
            exc=np.array(r["exc"]),
            raw=np.array(r["raw"]),
            sv=np.array(r["sv"]),
            fv=np.array(r["fv"]),
            avg_n=np.mean(r["n"]),
            ann_factor=12.0,
            nw_lag=1,
        )

    return out


# ---------------------------------------------------------------------------
# Long-short portfolio helper
# ---------------------------------------------------------------------------

def run_ls_daily(
    fp: pd.DataFrame,
    price_wide: pd.DataFrame,
    trading_days: list,
    test_start: str = "2024-01-01",
    test_end: str = "2025-12-31",
) -> dict:
    """
    Per-factor long-short: long Pos, short Neg cohort under daily rebalancing.
    Returns dict with keys: Sharpe, MDD, IR, Exc, Vol, IC, pval, avg_n.
    """
    cp, sp = forward_fill_v2(fp, trading_days, delay=1,
                              test_start=test_start, test_end=test_end)
    cohort_metrics = run_daily(cp, sp, price_wide, test_start, test_end)

    pos_m = cohort_metrics.get("Pos", {})
    neg_m = cohort_metrics.get("Neg", {})

    # L-S return = Pos raw return - Neg raw return (need to re-compute)
    # Re-derive from price data
    start_dt = pd.Timestamp(test_start)
    end_dt = pd.Timestamp(test_end)
    price_sub = price_wide.loc[start_dt:end_dt]
    ret = price_sub.pct_change().iloc[1:]

    cp_aligned = cp.reindex(ret.index)
    sp_aligned = sp.reindex(ret.index)

    ls_raw = []
    ls_exc = []
    bench_ret_s = ret.mean(axis=1, skipna=True)

    for date in ret.index:
        if date not in cp_aligned.index:
            continue

        pos_mask = cp_aligned.loc[date] == "Pos"
        neg_mask = cp_aligned.loc[date] == "Neg"
        available = ret.loc[date].dropna().index

        pos_tickers = [t for t in pos_mask[pos_mask].index if t in available]
        neg_tickers = [t for t in neg_mask[neg_mask].index if t in available]

        if len(pos_tickers) == 0 or len(neg_tickers) == 0:
            continue

        pos_ret = ret.loc[date, pos_tickers].mean()
        neg_ret = ret.loc[date, neg_tickers].mean()
        ls = pos_ret - neg_ret
        ls_raw.append(ls)

        b = bench_ret_s.loc[date]
        ls_exc.append(ls - b)

    if len(ls_raw) < 2:
        return {k: np.nan for k in ["Sharpe", "MDD", "IR", "Exc", "Vol", "IC", "pval", "avg_n"]}

    # IC using scores vs next-day return across all stocks
    sv_all, fv_all = [], []
    idx_list = list(ret.index)
    for i, date in enumerate(idx_list):
        if date not in sp_aligned.index:
            continue
        s_vals = sp_aligned.loc[date].dropna()
        if i + 1 < len(idx_list):
            next_date = idx_list[i + 1]
            fwd = ret.loc[next_date].reindex(s_vals.index)
            sv_all.extend(s_vals.values.tolist())
            fv_all.extend(fwd.values.tolist())

    return compute_metrics(
        exc=np.array(ls_exc),
        raw=np.array(ls_raw),
        sv=np.array(sv_all),
        fv=np.array(fv_all),
        avg_n=np.nan,
        ann_factor=252.0,
        nw_lag=21,
    )


def run_ls_monthly(
    fp: pd.DataFrame,
    price_wide: pd.DataFrame,
    trading_days: list,
    test_start: str = "2024-01-01",
    test_end: str = "2026-01-31",
) -> dict:
    """
    Per-factor long-short: long Pos, short Neg cohort under monthly rebalancing.
    Returns dict with keys: Sharpe, MDD, IR, Exc, Vol, IC, pval, avg_n.
    """
    cp, sp = forward_fill_v2(fp, trading_days, delay=1,
                              test_start=test_start, test_end=test_end)
    ftds = first_trading_days(trading_days, test_start, test_end)
    if len(ftds) < 2:
        return {k: np.nan for k in ["Sharpe", "MDD", "IR", "Exc", "Vol", "IC", "pval", "avg_n"]}

    ls_raw = []
    ls_exc = []
    sv_all, fv_all = [], []

    for i in range(len(ftds) - 1):
        entry_day = ftds[i]
        exit_day = ftds[i + 1]

        if entry_day not in cp.index:
            continue

        price_sub = price_wide.loc[entry_day:exit_day]
        if len(price_sub) < 2:
            continue
        period_ret = (price_sub.iloc[-1] / price_sub.iloc[0]) - 1.0
        bench_ret = period_ret.mean(skipna=True)

        cohort_row = cp.loc[entry_day]
        score_row = sp.loc[entry_day] if entry_day in sp.index else pd.Series(np.nan, index=cp.columns)

        pos_mask = cohort_row == "Pos"
        neg_mask = cohort_row == "Neg"
        available = period_ret.dropna().index

        pos_tickers = [t for t in pos_mask[pos_mask].index if t in available]
        neg_tickers = [t for t in neg_mask[neg_mask].index if t in available]

        if len(pos_tickers) == 0 or len(neg_tickers) == 0:
            continue

        pos_ret = period_ret[pos_tickers].mean()
        neg_ret = period_ret[neg_tickers].mean()
        ls = pos_ret - neg_ret
        ls_raw.append(ls)
        ls_exc.append(ls - bench_ret)

        # IC: score vs next-period return
        sv_all.extend(score_row.reindex(pos_tickers + neg_tickers).values.tolist())
        if i + 1 < len(ftds) - 1:
            next_entry = ftds[i + 1]
            next_exit = ftds[i + 2]
            price_next = price_wide.loc[next_entry:next_exit]
            if len(price_next) >= 2:
                fwd = (price_next.iloc[-1] / price_next.iloc[0]) - 1.0
                fv_all.extend(fwd.reindex(pos_tickers + neg_tickers).values.tolist())
            else:
                fv_all.extend([np.nan] * (len(pos_tickers) + len(neg_tickers)))
        else:
            fv_all.extend([np.nan] * (len(pos_tickers) + len(neg_tickers)))

    if len(ls_raw) < 2:
        return {k: np.nan for k in ["Sharpe", "MDD", "IR", "Exc", "Vol", "IC", "pval", "avg_n"]}

    return compute_metrics(
        exc=np.array(ls_exc),
        raw=np.array(ls_raw),
        sv=np.array(sv_all),
        fv=np.array(fv_all),
        avg_n=np.nan,
        ann_factor=12.0,
        nw_lag=1,
    )


# ---------------------------------------------------------------------------
# High-level model loader
# ---------------------------------------------------------------------------

def load_model_data(model_spec: tuple, test_start: str = "2024-01-01", test_end: str = "2025-12-31") -> pd.DataFrame:
    """
    Load inference data for a model spec (name, filename, use_votes, is_gpt).
    Returns DataFrame with columns: Date, Symbol, parent, factor, label, score.
    """
    name, filename, use_votes, is_gpt = model_spec
    if is_gpt:
        extract_dir = EXTRACT_DIR
        return load_gpt_teacher(extract_dir, start=test_start, end=test_end)
    else:
        path = os.path.join(DATA_DIR, filename)
        if not os.path.exists(path) and filename == "grpo_inf_ttc_overwrite.csv":
            fallback = os.path.join(DATA_DIR, "grpo_inf_ttc.csv")
            if os.path.exists(fallback):
                path = fallback
        return load_inference_csv(path, use_votes=use_votes)
