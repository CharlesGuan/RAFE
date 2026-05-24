from __future__ import annotations

import json
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from rafe.project_paths import ARTIFACTS_DIR, DATA_DIR, EXTRACT_DIR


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

MODEL_SPECS = [
    ("LM", None, False, False),
    ("GPT Teacher", None, False, True),
    ("SFT", "sft_inf.csv", False, False),
    ("DPO", "dpo_inf.csv", False, False),
    ("GRPO", "grpo_inf.csv", False, False),
    ("SFT-TTC", "sft_inf_ttc.csv", True, False),
    ("DPO-TTC", "dpo_inf_ttc.csv", True, False),
    ("GRPO-TTC", "grpo_inf_ttc.csv", True, False),
]

ORDINAL = {
    "very_negative": -2,
    "negative": -1,
    "neutral": 0,
    "positive": 1,
    "very_positive": 2,
}

DEFAULT_METRICS_ROOT = DATA_DIR
DEFAULT_EXTRACT_ROOT = EXTRACT_DIR
DEFAULT_PRICE_PATH = DATA_DIR / "daily_prices_2015_2026.csv"
DEFAULT_CACHE_DIR = ARTIFACTS_DIR / "performance"

DAILY_TEST_START = "2024-01-01"
DAILY_TEST_END = "2025-06-30"
MONTHLY_TEST_START = "2024-01-01"
MONTHLY_TEST_END = "2025-07-31"
TRAIN_START = "2015-01-01"
VAL_END = "2023-12-31"


def normalize_label(value: Any) -> str:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return ""
    return str(value).strip().lower().replace("-", "_").replace(" ", "_")


def coarse(label: Any) -> str:
    normalized = normalize_label(label)
    if normalized in {"very_negative", "negative", "neg", "n"}:
        return "Neg"
    if normalized in {"very_positive", "positive", "pos", "p"}:
        return "Pos"
    return "Neu"


def available_model_names() -> list[str]:
    return [spec[0] for spec in MODEL_SPECS]


def parse_model_list(value: str | None) -> list[str]:
    if not value or value.strip().lower() == "all":
        return available_model_names()
    requested = [part.strip() for part in value.split(",") if part.strip()]
    unknown = sorted(set(requested) - set(available_model_names()))
    if unknown:
        raise ValueError(f"Unknown model names: {', '.join(unknown)}")
    return requested


def parse_factor_list(value: str | None) -> list[str]:
    if not value or value.strip().lower() == "all":
        return list(PARENT_FACTORS)
    requested = [part.strip() for part in value.split(",") if part.strip()]
    unknown = sorted(set(requested) - set(PARENT_FACTORS))
    if unknown:
        raise ValueError(f"Unknown factor names: {', '.join(unknown)}")
    return requested


def _task13_paths(extract_dir: Path) -> list[Path]:
    return sorted(p for p in extract_dir.rglob("*TASK13_AUDIT*.json") if "_clean" not in p.name)


def _parse_date_from_path(path: Path, data: dict[str, Any] | None = None) -> pd.Timestamp | None:
    if isinstance(data, dict):
        report_date = (data.get("metadata") or {}).get("report_date")
        if report_date:
            parsed = pd.to_datetime(report_date, errors="coerce")
            if pd.notna(parsed):
                return parsed
    parts = path.name.split("_")
    if len(parts) < 3:
        return None
    try:
        month, day, year = parts[1].split("-")
        return pd.Timestamp(f"{year}-{month}-{day}")
    except Exception:
        return None


def _load_json(path: Path) -> Any | None:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def load_gpt_teacher(extract_dir: Path, start: str, end: str) -> pd.DataFrame:
    start_dt = pd.Timestamp(start)
    end_dt = pd.Timestamp(end)
    rows: list[dict[str, Any]] = []
    for path in _task13_paths(extract_dir):
        data = _load_json(path)
        date = _parse_date_from_path(path, data if isinstance(data, dict) else None)
        if date is None or not (start_dt <= date <= end_dt):
            continue
        if not isinstance(data, dict):
            continue
        ticker = str(((data.get("metadata") or {}).get("ticker")) or path.parent.name).strip()
        for item in data.get("factor_audits", []) or []:
            factor = str(item.get("factor") or "").strip()
            audit_result = item.get("audit_result") or {}
            label = normalize_label(audit_result.get("sentiment_label") or item.get("sentiment_label"))
            if label not in ORDINAL:
                continue
            confidence = pd.to_numeric(audit_result.get("confidence_score", 1.0), errors="coerce")
            confidence = float(confidence) if pd.notna(confidence) else 1.0
            rows.append(
                {
                    "Date": date,
                    "Symbol": ticker,
                    "parent": factor.split(".")[0],
                    "factor": factor,
                    "label": label,
                    "score": ORDINAL[label] * confidence,
                }
            )
    if not rows:
        return pd.DataFrame(columns=["Date", "Symbol", "parent", "factor", "label", "score"])
    df = pd.DataFrame(rows)
    df["Date"] = pd.to_datetime(df["Date"])
    return df


def load_lm_signals(extract_dir: Path, start: str, end: str) -> pd.DataFrame:
    try:
        import pysentiment2 as ps

        lm = ps.LM()
    except Exception as exc:
        raise RuntimeError("LM model requires pysentiment2. Install it to include LM metrics.") from exc

    rows: list[dict[str, Any]] = []
    start_dt = pd.Timestamp(start)
    end_dt = pd.Timestamp(end)
    for path in _task13_paths(extract_dir):
        data = _load_json(path)
        date = _parse_date_from_path(path, data if isinstance(data, dict) else None)
        if date is None or not (start_dt <= date <= end_dt):
            continue
        if not isinstance(data, dict):
            continue
        ticker = str(((data.get("metadata") or {}).get("ticker")) or path.parent.name).strip()
        for item in data.get("factor_audits", []) or []:
            factor = str(item.get("factor") or "").strip()
            evidence_rows = item.get("evidence_used") or []
            quotes = []
            for evidence in evidence_rows:
                if isinstance(evidence, dict):
                    quote = str(evidence.get("original_quote") or "").strip()
                    if quote:
                        quotes.append(quote)
            if not factor or not quotes:
                continue
            polarity = lm.get_score(lm.tokenize(" ".join(quotes))).get("Polarity", 0)
            label = "positive" if polarity > 0 else ("negative" if polarity < 0 else "neutral")
            rows.append(
                {
                    "Date": date,
                    "Symbol": ticker,
                    "parent": factor.split(".")[0],
                    "factor": factor,
                    "label": label,
                    "score": polarity,
                }
            )
    if not rows:
        return pd.DataFrame(columns=["Date", "Symbol", "parent", "factor", "label", "score"])
    df = pd.DataFrame(rows)
    df["Date"] = pd.to_datetime(df["Date"])
    return df


def load_inference_csv(path: Path, use_votes: bool, start: str, end: str) -> pd.DataFrame:
    actual_path = path
    if not actual_path.exists() and actual_path.name == "grpo_inf_ttc.csv":
        overwrite = actual_path.with_name("grpo_inf_ttc_overwrite.csv")
        if overwrite.exists():
            actual_path = overwrite
    if not actual_path.exists():
        return pd.DataFrame(columns=["Date", "Symbol", "parent", "factor", "label", "score"])

    df = pd.read_csv(actual_path)
    if "Date" not in df.columns or "Signal" not in df.columns:
        return pd.DataFrame(columns=["Date", "Symbol", "parent", "factor", "label", "score"])

    df = df.copy()
    df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
    df = df[(df["Date"] >= pd.Timestamp(start)) & (df["Date"] <= pd.Timestamp(end))]
    df = df.dropna(subset=["Signal"])
    df["label"] = df["Signal"].map(normalize_label)
    df = df[df["label"].isin(ORDINAL)]
    if "Factor" in df.columns and "factor" not in df.columns:
        df = df.rename(columns={"Factor": "factor"})
    if "factor" not in df.columns:
        df["factor"] = ""
    if "Symbol" not in df.columns:
        df["Symbol"] = df.get("Ticker", "")

    if use_votes and "Votes" in df.columns:
        def confidence_from_votes(row: pd.Series) -> float:
            try:
                votes = json.loads(row["Votes"])
                total = sum(votes.values())
                return float(votes.get(row["Signal"], 0) / total) if total else np.nan
            except Exception:
                return np.nan

        df["conf"] = df.apply(confidence_from_votes, axis=1)
    else:
        df["conf"] = pd.to_numeric(df.get("Confidence", 1.0), errors="coerce")
    df["conf"] = df["conf"].fillna(1.0)
    df["score"] = df["label"].map(ORDINAL) * df["conf"]
    df["parent"] = df["factor"].astype(str).str.split(".").str[0]
    return df[["Date", "Symbol", "parent", "factor", "label", "score"]].copy()


def load_model_data(
    model_name: str,
    metrics_root: Path,
    extract_root: Path,
    start: str,
    end: str,
) -> pd.DataFrame:
    for name, filename, use_votes, is_gpt in MODEL_SPECS:
        if name != model_name:
            continue
        if name == "LM":
            return load_lm_signals(extract_root, start=start, end=end)
        if is_gpt:
            return load_gpt_teacher(extract_root, start=start, end=end)
        return load_inference_csv(metrics_root / str(filename), use_votes=use_votes, start=start, end=end)
    raise ValueError(f"Unknown model name: {model_name}")


def load_selected_models(
    model_names: list[str],
    metrics_root: Path,
    extract_root: Path,
    start: str,
    end: str,
) -> dict[str, pd.DataFrame]:
    out: dict[str, pd.DataFrame] = {}
    for name in model_names:
        try:
            frame = load_model_data(name, metrics_root=metrics_root, extract_root=extract_root, start=start, end=end)
        except RuntimeError as exc:
            warnings.warn(str(exc))
            continue
        if frame.empty:
            warnings.warn(f"No rows available for model `{name}` in the requested date range.")
            continue
        out[name] = frame
    return out


def load_price_panel(path: Path) -> tuple[pd.DataFrame, list[pd.Timestamp]]:
    df = pd.read_csv(path)
    df["Date"] = pd.to_datetime(df["Date"])
    price_wide = df.pivot(index="Date", columns="Ticker", values="Adj Close").sort_index()
    return price_wide, list(price_wide.index)


def first_trading_days(cal: list[pd.Timestamp], start: str, end: str) -> list[pd.Timestamp]:
    start_dt = pd.Timestamp(start)
    end_dt = pd.Timestamp(end)
    cal_arr = pd.DatetimeIndex(cal)
    cal_arr = cal_arr[(cal_arr >= start_dt) & (cal_arr <= end_dt)]
    result: list[pd.Timestamp] = []
    seen = set()
    for date in cal_arr:
        key = (date.year, date.month)
        if key not in seen:
            seen.add(key)
            result.append(date)
    return sorted(result)


def newey_west_tstat(x: np.ndarray, lag: int) -> tuple[float, float]:
    x = np.asarray(x, dtype=float)
    x = x[~np.isnan(x)]
    n = len(x)
    if n < 2:
        return (np.nan, np.nan)
    mu = x.mean()
    demeaned = x - mu
    gamma0 = np.dot(demeaned, demeaned) / n
    nw_var = gamma0
    for ell in range(1, lag + 1):
        weight = 1.0 - ell / (lag + 1.0)
        gamma_l = np.dot(demeaned[ell:], demeaned[:-ell]) / n
        nw_var += 2.0 * weight * gamma_l
    if nw_var <= 0:
        return (np.nan, np.nan)
    se = np.sqrt(nw_var / n)
    t_stat = mu / se
    p_value = 2.0 * (1.0 - stats.t.cdf(abs(t_stat), df=n - 1))
    return (float(t_stat), float(p_value))


def compute_metrics(
    exc: np.ndarray,
    raw: np.ndarray,
    sv: np.ndarray,
    fv: np.ndarray,
    avg_n: float,
    ann_factor: float,
    nw_lag: int,
) -> dict:
    exc = np.asarray(exc, dtype=float)
    raw = np.asarray(raw, dtype=float)
    std_raw = np.std(raw, ddof=1)
    sharpe = (np.mean(raw) / std_raw * np.sqrt(ann_factor)) if std_raw > 0 else np.nan
    cum = np.cumprod(1.0 + raw)
    running_max = np.maximum.accumulate(cum)
    drawdowns = (running_max - cum) / running_max
    mdd = float(np.max(drawdowns)) * 100.0 if len(drawdowns) > 0 else np.nan
    std_exc = np.std(exc, ddof=1)
    ir = (np.mean(exc) / std_exc * np.sqrt(ann_factor)) if std_exc > 0 else np.nan
    exc_pct = np.mean(exc) * ann_factor * 100.0
    vol_pct = std_exc * np.sqrt(ann_factor) * 100.0
    sv = np.asarray(sv, dtype=float)
    fv = np.asarray(fv, dtype=float)
    mask = ~np.isnan(sv) & ~np.isnan(fv)
    ic = np.nan
    if mask.sum() > 2 and np.nanstd(sv[mask]) > 0 and np.nanstd(fv[mask]) > 0:
        ic, _ = stats.spearmanr(sv[mask], fv[mask])
    _, pval = newey_west_tstat(exc, nw_lag)
    return {
        "Sharpe": round(sharpe, 3) if not np.isnan(sharpe) else np.nan,
        "MDD": round(mdd, 2) if not np.isnan(mdd) else np.nan,
        "IR": round(ir, 3) if not np.isnan(ir) else np.nan,
        "Exc": round(exc_pct, 2) if not np.isnan(exc_pct) else np.nan,
        "Vol": round(vol_pct, 2) if not np.isnan(vol_pct) else np.nan,
        "IC": round(ic, 4) if not np.isnan(ic) else np.nan,
        "pval": round(pval, 4) if not np.isnan(pval) else np.nan,
        "avg_n": round(avg_n, 1) if not np.isnan(avg_n) else np.nan,
    }


def forward_fill_v2(
    fp: pd.DataFrame,
    trading_days: list[pd.Timestamp],
    delay: int,
    test_start: str,
    test_end: str,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    start_dt = pd.Timestamp(test_start)
    end_dt = pd.Timestamp(test_end)
    fp = fp.copy()
    fp["Date"] = pd.to_datetime(fp["Date"])

    def _agg(group: pd.DataFrame) -> pd.Series:
        label_counts = group["label"].value_counts()
        label = label_counts.index[0] if len(label_counts) > 0 else "neutral"
        score = group["score"].mean()
        return pd.Series({"label": label, "score": score})

    agg = fp.groupby(["Date", "Symbol"]).apply(_agg, include_groups=False).reset_index()
    cal = pd.DatetimeIndex([d for d in trading_days if start_dt <= d <= end_dt])
    label_raw = agg.pivot(index="Date", columns="Symbol", values="label")
    score_raw = agg.pivot(index="Date", columns="Symbol", values="score")
    label_cal = label_raw.reindex(cal)
    score_cal = score_raw.reindex(cal)
    if delay > 0:
        label_cal = label_cal.shift(delay)
        score_cal = score_cal.shift(delay)
    label_ffill = label_cal.ffill()
    score_ffill = score_cal.ffill()
    cohort_panel = label_ffill.map(lambda x: coarse(x) if isinstance(x, str) else np.nan)
    score_panel = score_ffill.astype(float)
    return cohort_panel, score_panel


def run_daily(
    cp: pd.DataFrame,
    sp: pd.DataFrame,
    price_wide: pd.DataFrame,
    test_start: str,
    test_end: str,
) -> dict:
    start_dt = pd.Timestamp(test_start)
    end_dt = pd.Timestamp(test_end)
    price_sub = price_wide.loc[start_dt:end_dt]
    ret = price_sub.pct_change(fill_method=None).iloc[1:]
    cp_aligned = cp.reindex(ret.index)
    sp_aligned = sp.reindex(ret.index)
    cohorts = ["Neg", "Neu", "Pos"]
    results = {}
    bench_ret = ret.mean(axis=1, skipna=True)
    for cohort in cohorts:
        exc_list = []
        raw_list = []
        scores_list = []
        fwd_list = []
        n_list = []
        for i, date in enumerate(ret.index):
            mask = cp_aligned.loc[date] == cohort
            tickers = mask[mask].index.tolist()
            available = ret.loc[date].dropna().index
            tickers = [ticker for ticker in tickers if ticker in available]
            if not tickers:
                continue
            cohort_return = ret.loc[date, tickers].mean()
            benchmark = bench_ret.loc[date]
            exc_list.append(cohort_return - benchmark)
            raw_list.append(cohort_return)
            n_list.append(len(tickers))
            scores_list.extend(sp_aligned.loc[date, tickers].values.tolist())
            if i + 1 < len(ret.index):
                next_date = ret.index[i + 1]
                fwd_list.extend(ret.loc[next_date, tickers].values.tolist())
            else:
                fwd_list.extend([np.nan] * len(tickers))
        if len(exc_list) < 2:
            results[cohort] = {key: np.nan for key in ["Sharpe", "MDD", "IR", "Exc", "Vol", "IC", "pval", "avg_n"]}
            continue
        results[cohort] = compute_metrics(
            exc=np.array(exc_list),
            raw=np.array(raw_list),
            sv=np.array(scores_list),
            fv=np.array(fwd_list),
            avg_n=np.mean(n_list),
            ann_factor=252.0,
            nw_lag=21,
        )
    return results


def run_monthly(
    cp: pd.DataFrame,
    sp: pd.DataFrame,
    price_wide: pd.DataFrame,
    trading_days: list[pd.Timestamp],
    test_start: str,
    test_end: str,
) -> dict:
    ftds = first_trading_days(trading_days, test_start, test_end)
    if len(ftds) < 2:
        return {}
    cohorts = ["Neg", "Neu", "Pos"]
    raw = {cohort: {"exc": [], "raw": [], "sv": [], "fv": [], "n": []} for cohort in cohorts}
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
        score_row = sp.loc[entry_day] if entry_day in sp.index else pd.Series(np.nan, index=cp.columns)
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
        for cohort in cohorts:
            mask = cohort_row == cohort
            tickers = mask[mask].index.tolist()
            available = period_ret.dropna().index
            tickers = [ticker for ticker in tickers if ticker in available]
            if not tickers:
                continue
            cohort_return = period_ret[tickers].mean()
            raw[cohort]["exc"].append(cohort_return - bench_ret)
            raw[cohort]["raw"].append(cohort_return)
            raw[cohort]["n"].append(len(tickers))
            raw[cohort]["sv"].extend(score_row[tickers].values.astype(float).tolist())
            raw[cohort]["fv"].extend(fwd_period_ret.reindex(tickers).values.astype(float).tolist())
    out = {}
    for cohort in cohorts:
        values = raw[cohort]
        if len(values["exc"]) < 2:
            out[cohort] = {key: np.nan for key in ["Sharpe", "MDD", "IR", "Exc", "Vol", "IC", "pval", "avg_n"]}
            continue
        out[cohort] = compute_metrics(
            exc=np.array(values["exc"]),
            raw=np.array(values["raw"]),
            sv=np.array(values["sv"]),
            fv=np.array(values["fv"]),
            avg_n=np.mean(values["n"]),
            ann_factor=12.0,
            nw_lag=1,
        )
    return out


def aggregate_factor_majority(fp: pd.DataFrame) -> pd.DataFrame:
    to_fine = {"Neg": "negative", "Neu": "neutral", "Pos": "positive"}
    records = []
    for (date, symbol, parent), group in fp.groupby(["Date", "Symbol", "parent"]):
        coarse_labels = group["label"].map(coarse)
        n_pos = (coarse_labels == "Pos").sum()
        n_neg = (coarse_labels == "Neg").sum()
        majority = "Pos" if n_pos > n_neg else ("Neg" if n_neg > n_pos else "Neu")
        records.append(
            {
                "Date": date,
                "Symbol": symbol,
                "parent": parent,
                "factor": parent,
                "label": to_fine[majority],
                "score": group["score"].mean(),
            }
        )
    if not records:
        return pd.DataFrame(columns=["Date", "Symbol", "parent", "factor", "label", "score"])
    df = pd.DataFrame(records)
    df["Date"] = pd.to_datetime(df["Date"])
    return df


def run_ls_daily(
    fp: pd.DataFrame,
    price_wide: pd.DataFrame,
    trading_days: list[pd.Timestamp],
    test_start: str,
    test_end: str,
) -> dict:
    cp, sp = forward_fill_v2(fp, trading_days, delay=1, test_start=test_start, test_end=test_end)
    start_dt = pd.Timestamp(test_start)
    end_dt = pd.Timestamp(test_end)
    ret = price_wide.loc[start_dt:end_dt].pct_change(fill_method=None).iloc[1:]
    cp_aligned = cp.reindex(ret.index)
    sp_aligned = sp.reindex(ret.index)
    bench_ret = ret.mean(axis=1, skipna=True)
    ls_raw = []
    ls_exc = []
    sv_all = []
    fv_all = []
    dates = list(ret.index)
    for i, date in enumerate(dates):
        pos_mask = cp_aligned.loc[date] == "Pos"
        neg_mask = cp_aligned.loc[date] == "Neg"
        available = ret.loc[date].dropna().index
        pos_tickers = [ticker for ticker in pos_mask[pos_mask].index if ticker in available]
        neg_tickers = [ticker for ticker in neg_mask[neg_mask].index if ticker in available]
        if not pos_tickers or not neg_tickers:
            continue
        pos_ret = ret.loc[date, pos_tickers].mean()
        neg_ret = ret.loc[date, neg_tickers].mean()
        ls = pos_ret - neg_ret
        ls_raw.append(ls)
        ls_exc.append(ls - bench_ret.loc[date])
        all_tickers = pos_tickers + neg_tickers
        if i + 1 < len(dates):
            sv_all.extend(sp_aligned.loc[date, all_tickers].values.tolist())
            fv_all.extend(ret.loc[dates[i + 1], all_tickers].values.tolist())
    if len(ls_raw) < 2:
        return {key: np.nan for key in ["Sharpe", "MDD", "IR", "Exc", "Vol", "IC", "pval", "avg_n"]}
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
    trading_days: list[pd.Timestamp],
    test_start: str,
    test_end: str,
) -> dict:
    cp, sp = forward_fill_v2(fp, trading_days, delay=1, test_start=test_start, test_end=test_end)
    ftds = first_trading_days(trading_days, test_start, test_end)
    if len(ftds) < 2:
        return {key: np.nan for key in ["Sharpe", "MDD", "IR", "Exc", "Vol", "IC", "pval", "avg_n"]}
    ls_raw = []
    ls_exc = []
    sv_all = []
    fv_all = []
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
        available = period_ret.dropna().index
        pos_tickers = [ticker for ticker in cohort_row[cohort_row == "Pos"].index if ticker in available]
        neg_tickers = [ticker for ticker in cohort_row[cohort_row == "Neg"].index if ticker in available]
        if not pos_tickers or not neg_tickers:
            continue
        pos_ret = period_ret[pos_tickers].mean()
        neg_ret = period_ret[neg_tickers].mean()
        ls = pos_ret - neg_ret
        ls_raw.append(ls)
        ls_exc.append(ls - bench_ret)
        tickers = pos_tickers + neg_tickers
        sv_all.extend(score_row.reindex(tickers).values.tolist())
        if i + 1 < len(ftds) - 1:
            next_entry = ftds[i + 1]
            next_exit = ftds[i + 2]
            next_prices = price_wide.loc[next_entry:next_exit]
            if len(next_prices) >= 2:
                fwd = (next_prices.iloc[-1] / next_prices.iloc[0]) - 1.0
                fv_all.extend(fwd.reindex(tickers).values.tolist())
            else:
                fv_all.extend([np.nan] * len(tickers))
        else:
            fv_all.extend([np.nan] * len(tickers))
    if len(ls_raw) < 2:
        return {key: np.nan for key in ["Sharpe", "MDD", "IR", "Exc", "Vol", "IC", "pval", "avg_n"]}
    return compute_metrics(
        exc=np.array(ls_exc),
        raw=np.array(ls_raw),
        sv=np.array(sv_all),
        fv=np.array(fv_all),
        avg_n=np.nan,
        ann_factor=12.0,
        nw_lag=1,
    )


def build_filing_majority_vote(fp: pd.DataFrame) -> pd.DataFrame:
    coarse_map = {"very_negative": "Neg", "negative": "Neg", "neutral": "Neu", "positive": "Pos", "very_positive": "Pos"}
    to_fine = {"Neg": "negative", "Neu": "neutral", "Pos": "positive"}
    records = []
    for (date, symbol), group in fp.groupby(["Date", "Symbol"]):
        valid = group[group["label"].isin(coarse_map)]
        if valid.empty:
            continue
        labels = valid["label"].map(coarse_map)
        n_pos = (labels == "Pos").sum()
        n_neg = (labels == "Neg").sum()
        majority = "Pos" if n_pos > n_neg else ("Neg" if n_neg > n_pos else "Neu")
        records.append(
            {
                "Date": date,
                "Symbol": symbol,
                "parent": "filing_one_step",
                "factor": "filing_one_step",
                "label": to_fine[majority],
                "score": group["score"].mean(),
            }
        )
    if not records:
        return pd.DataFrame(columns=["Date", "Symbol", "parent", "factor", "label", "score"])
    df = pd.DataFrame(records)
    df["Date"] = pd.to_datetime(df["Date"])
    return df


def build_filing_two_step_vote(fp: pd.DataFrame) -> pd.DataFrame:
    coarse_map = {"very_negative": "Neg", "negative": "Neg", "neutral": "Neu", "positive": "Pos", "very_positive": "Pos"}
    to_fine = {"Neg": "negative", "Neu": "neutral", "Pos": "positive"}
    records = []
    for (date, symbol), group in fp.groupby(["Date", "Symbol"]):
        valid = group[group["label"].isin(coarse_map)].copy()
        if valid.empty:
            continue
        valid["coarse"] = valid["label"].map(coarse_map)
        parent_votes: list[str] = []
        for _, parent_group in valid.groupby("parent"):
            n_pos = (parent_group["coarse"] == "Pos").sum()
            n_neg = (parent_group["coarse"] == "Neg").sum()
            parent_votes.append("Pos" if n_pos > n_neg else ("Neg" if n_neg > n_pos else "Neu"))
        n_pos = parent_votes.count("Pos")
        n_neg = parent_votes.count("Neg")
        majority = "Pos" if n_pos > n_neg else ("Neg" if n_neg > n_pos else "Neu")
        records.append(
            {
                "Date": date,
                "Symbol": symbol,
                "parent": "filing_two_step",
                "factor": "filing_two_step",
                "label": to_fine[majority],
                "score": group["score"].mean(),
            }
        )
    if not records:
        return pd.DataFrame(columns=["Date", "Symbol", "parent", "factor", "label", "score"])
    df = pd.DataFrame(records)
    df["Date"] = pd.to_datetime(df["Date"])
    return df


def _spearman_ic(
    fp_factor: pd.DataFrame,
    ticker: str,
    cal_val: pd.DatetimeIndex,
    fwd_ret_21: pd.DataFrame,
    bench_21: pd.Series,
) -> float:
    ordinals = []
    fwd_returns = []
    for _, row in fp_factor.iterrows():
        after = cal_val[cal_val >= row["Date"]]
        if not len(after):
            continue
        signal_date = after[0]
        if signal_date in fwd_ret_21.index and ticker in fwd_ret_21.columns:
            fwd = fwd_ret_21.loc[signal_date, ticker]
            bench = bench_21.loc[signal_date] if signal_date in bench_21.index else np.nan
            exc = fwd - bench
            if not np.isnan(exc):
                ordinals.append(ORDINAL.get(row["label"], 0))
                fwd_returns.append(exc)
    if len(ordinals) < 3:
        return np.nan
    if len(set(ordinals)) <= 1 or len(set(fwd_returns)) <= 1:
        return np.nan
    rho, _ = stats.spearmanr(ordinals, fwd_returns)
    return abs(rho)


def _ic_setup(fp: pd.DataFrame, price_wide: pd.DataFrame, trading_days: list[pd.Timestamp]) -> tuple[pd.DataFrame, pd.Series, pd.DatetimeIndex] | None:
    start_dt = pd.Timestamp(TRAIN_START)
    end_dt = pd.Timestamp(VAL_END)
    price_val = price_wide.loc[start_dt:end_dt]
    if len(price_val) < 22:
        return None
    fwd_ret_21 = (price_val.shift(-21) / price_val) - 1.0
    bench_21 = fwd_ret_21.mean(axis=1, skipna=True)
    cal_val = pd.DatetimeIndex([date for date in trading_days if start_dt <= date <= end_dt])
    return fwd_ret_21, bench_21, cal_val


def compute_ic_topk_subfactors(
    gpt_frame: pd.DataFrame,
    price_wide: pd.DataFrame,
    trading_days: list[pd.Timestamp],
    top_k: int,
) -> pd.DataFrame:
    setup = _ic_setup(gpt_frame, price_wide, trading_days)
    if setup is None or gpt_frame.empty:
        return pd.DataFrame(columns=["ticker", "parent", "factor", "abs_rho", "rank"])
    fwd_ret_21, bench_21, cal_val = setup
    rows = []
    for ticker in gpt_frame["Symbol"].unique():
        ticker_frame = gpt_frame[gpt_frame["Symbol"] == ticker]
        scores = []
        for factor in ticker_frame["factor"].unique():
            factor_frame = ticker_frame[ticker_frame["factor"] == factor].sort_values("Date")
            parent = factor_frame["parent"].iloc[0] if not factor_frame.empty else ""
            rho = _spearman_ic(factor_frame, ticker, cal_val, fwd_ret_21, bench_21)
            if not np.isnan(rho):
                scores.append((rho, factor, parent))
        scores.sort(reverse=True)
        for rank, (rho, factor, parent) in enumerate(scores[:top_k], start=1):
            rows.append({"ticker": ticker, "parent": parent, "factor": factor, "abs_rho": round(rho, 4), "rank": rank})
    return pd.DataFrame(rows)


def compute_ic_topk_parents(
    gpt_frame: pd.DataFrame,
    price_wide: pd.DataFrame,
    trading_days: list[pd.Timestamp],
    top_k: int,
) -> pd.DataFrame:
    setup = _ic_setup(gpt_frame, price_wide, trading_days)
    if setup is None or gpt_frame.empty:
        return pd.DataFrame(columns=["ticker", "parent", "parent_ic", "rank"])
    fwd_ret_21, bench_21, cal_val = setup
    rows = []
    for ticker in gpt_frame["Symbol"].unique():
        ticker_frame = gpt_frame[gpt_frame["Symbol"] == ticker]
        parent_scores: dict[str, float] = {}
        for parent in ticker_frame["parent"].unique():
            parent_frame = ticker_frame[ticker_frame["parent"] == parent]
            best = 0.0
            for factor in parent_frame["factor"].unique():
                factor_frame = parent_frame[parent_frame["factor"] == factor].sort_values("Date")
                rho = _spearman_ic(factor_frame, ticker, cal_val, fwd_ret_21, bench_21)
                if not np.isnan(rho) and rho > best:
                    best = rho
            if best > 0:
                parent_scores[parent] = best
        sorted_parents = sorted(parent_scores.items(), key=lambda item: item[1], reverse=True)
        for rank, (parent, ic_value) in enumerate(sorted_parents[:top_k], start=1):
            rows.append({"ticker": ticker, "parent": parent, "parent_ic": round(ic_value, 4), "rank": rank})
    return pd.DataFrame(rows)


def load_or_compute_ic_caches(
    cache_dir: Path,
    gpt_frame: pd.DataFrame,
    price_wide: pd.DataFrame,
    trading_days: list[pd.Timestamp],
    top_k: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    cache_dir.mkdir(parents=True, exist_ok=True)
    subfactor_cache = cache_dir / f"ic_top{top_k}_subfactors.csv"
    parent_cache = cache_dir / f"ic_top{top_k}_parents.csv"
    if subfactor_cache.exists():
        topk_subfactors = pd.read_csv(subfactor_cache)
    else:
        topk_subfactors = compute_ic_topk_subfactors(gpt_frame, price_wide, trading_days, top_k)
        topk_subfactors.to_csv(subfactor_cache, index=False)
    if parent_cache.exists():
        topk_parents = pd.read_csv(parent_cache)
    else:
        topk_parents = compute_ic_topk_parents(gpt_frame, price_wide, trading_days, top_k)
        topk_parents.to_csv(parent_cache, index=False)
    return topk_subfactors, topk_parents


def apply_ic_filter_topk(fp: pd.DataFrame, topk_subfactors: pd.DataFrame) -> pd.DataFrame:
    if topk_subfactors.empty:
        return fp
    keep = set(zip(topk_subfactors["ticker"], topk_subfactors["factor"]))
    mask = fp.apply(lambda row: (row["Symbol"], row["factor"]) in keep, axis=1)
    filtered = fp[mask].copy()
    return filtered if not filtered.empty else fp


def apply_ic_filter_top_parents(fp: pd.DataFrame, topk_parents: pd.DataFrame) -> pd.DataFrame:
    if topk_parents.empty:
        return fp
    keep = set(zip(topk_parents["ticker"], topk_parents["parent"]))
    mask = fp.apply(lambda row: (row["Symbol"], row["parent"]) in keep, axis=1)
    filtered = fp[mask].copy()
    return filtered if not filtered.empty else fp


def compute_filing_ls_daily(cp: pd.DataFrame, sp: pd.DataFrame, price_wide: pd.DataFrame, test_start: str, test_end: str) -> dict:
    start_dt = pd.Timestamp(test_start)
    end_dt = pd.Timestamp(test_end)
    ret = price_wide.loc[start_dt:end_dt].pct_change(fill_method=None).iloc[1:]
    cp_aligned = cp.reindex(ret.index)
    sp_aligned = sp.reindex(ret.index)
    dates = list(ret.index)
    pos_by_date = {}
    neg_by_date = {}
    sc_list = []
    fv_list = []
    n_list = []
    for i, date in enumerate(dates):
        row = cp_aligned.loc[date]
        available = ret.loc[date].dropna().index
        pos_tickers = [ticker for ticker in row[row == "Pos"].index if ticker in available]
        neg_tickers = [ticker for ticker in row[row == "Neg"].index if ticker in available]
        if pos_tickers:
            pos_by_date[date] = ret.loc[date, pos_tickers].mean()
        if neg_tickers:
            neg_by_date[date] = ret.loc[date, neg_tickers].mean()
        tickers = pos_tickers + neg_tickers
        if tickers and i + 1 < len(dates):
            sc_list.extend(sp_aligned.loc[date, tickers].values.astype(float).tolist())
            fv_list.extend(ret.loc[dates[i + 1], tickers].values.astype(float).tolist())
            n_list.append(len(tickers))
    common = sorted(set(pos_by_date) & set(neg_by_date))
    if len(common) < 2:
        return {key: np.nan for key in ["IR", "Sharpe", "Exc", "Vol", "MDD", "IC", "pval", "avg_n"]}
    spread = np.array([pos_by_date[date] - neg_by_date[date] for date in common])
    ls_std = spread.std(ddof=1)
    ls_sharpe = spread.mean() / ls_std * np.sqrt(252.0) if ls_std > 0 else np.nan
    ann_exc = spread.mean() * 252.0 * 100.0
    ls_vol = ls_std * np.sqrt(252.0) * 100.0
    cum = np.cumprod(1 + spread)
    peak = np.maximum.accumulate(cum)
    ls_mdd = ((cum - peak) / peak).min() * 100.0
    _, pval = newey_west_tstat(spread, lag=21)
    sc_arr = np.array(sc_list)
    fv_arr = np.array(fv_list)
    mask = ~(np.isnan(sc_arr) | np.isnan(fv_arr))
    ic, _ = stats.spearmanr(sc_arr[mask], fv_arr[mask]) if mask.sum() >= 10 and np.nanstd(sc_arr[mask]) > 0 and np.nanstd(fv_arr[mask]) > 0 else (np.nan, np.nan)
    avg_n = np.mean(n_list) if n_list else np.nan
    return {
        "IR": round(ls_sharpe, 2) if not np.isnan(ls_sharpe) else np.nan,
        "Sharpe": round(ls_sharpe, 2) if not np.isnan(ls_sharpe) else np.nan,
        "Exc": round(ann_exc, 1) if not np.isnan(ann_exc) else np.nan,
        "Vol": round(ls_vol, 1) if not np.isnan(ls_vol) else np.nan,
        "MDD": round(ls_mdd, 1) if not np.isnan(ls_mdd) else np.nan,
        "IC": round(ic, 3) if not np.isnan(ic) else np.nan,
        "pval": round(pval, 4) if not np.isnan(pval) else np.nan,
        "avg_n": round(avg_n, 1) if not np.isnan(avg_n) else np.nan,
    }


def compute_filing_ls_monthly(
    cp: pd.DataFrame,
    sp: pd.DataFrame,
    price_wide: pd.DataFrame,
    trading_days: list[pd.Timestamp],
    test_start: str,
    test_end: str,
) -> dict:
    ftds = first_trading_days(trading_days, test_start, test_end)
    if len(ftds) < 2:
        return {key: np.nan for key in ["IR", "Sharpe", "Exc", "Vol", "MDD", "IC", "pval", "avg_n"]}
    spread_list = []
    sc_list = []
    fv_list = []
    n_list = []
    for i in range(len(ftds) - 1):
        entry_day = ftds[i]
        exit_day = ftds[i + 1]
        if entry_day not in cp.index:
            continue
        price_sub = price_wide.loc[entry_day:exit_day]
        if len(price_sub) < 2:
            continue
        period_ret = (price_sub.iloc[-1] / price_sub.iloc[0]) - 1.0
        cohort_row = cp.loc[entry_day]
        score_row = sp.loc[entry_day] if entry_day in sp.index else pd.Series(dtype=float)
        available = period_ret.dropna().index
        pos_tickers = [ticker for ticker in cohort_row[cohort_row == "Pos"].index if ticker in available]
        neg_tickers = [ticker for ticker in cohort_row[cohort_row == "Neg"].index if ticker in available]
        if not pos_tickers or not neg_tickers:
            continue
        spread_list.append(period_ret[pos_tickers].mean() - period_ret[neg_tickers].mean())
        tickers = pos_tickers + neg_tickers
        n_list.append(len(tickers))
        if i + 1 < len(ftds) - 1:
            next_entry = ftds[i + 1]
            next_exit = ftds[i + 2]
            next_prices = price_wide.loc[next_entry:next_exit]
            fwd = ((next_prices.iloc[-1] / next_prices.iloc[0]) - 1.0) if len(next_prices) >= 2 else pd.Series(np.nan, index=period_ret.index)
        else:
            fwd = pd.Series(np.nan, index=period_ret.index)
        sc_list.extend(score_row.reindex(tickers).values.astype(float).tolist())
        fv_list.extend(fwd.reindex(tickers).values.astype(float).tolist())
    if len(spread_list) < 2:
        return {key: np.nan for key in ["IR", "Sharpe", "Exc", "Vol", "MDD", "IC", "pval", "avg_n"]}
    spread = np.array(spread_list)
    ls_std = spread.std(ddof=1)
    ls_sharpe = spread.mean() / ls_std * np.sqrt(12.0) if ls_std > 0 else np.nan
    ann_exc = spread.mean() * 12.0 * 100.0
    ls_vol = ls_std * np.sqrt(12.0) * 100.0
    cum = np.cumprod(1 + spread)
    peak = np.maximum.accumulate(cum)
    ls_mdd = ((cum - peak) / peak).min() * 100.0
    _, pval = newey_west_tstat(spread, lag=1)
    sc_arr = np.array(sc_list)
    fv_arr = np.array(fv_list)
    mask = ~(np.isnan(sc_arr) | np.isnan(fv_arr))
    ic, _ = stats.spearmanr(sc_arr[mask], fv_arr[mask]) if mask.sum() >= 5 and np.nanstd(sc_arr[mask]) > 0 and np.nanstd(fv_arr[mask]) > 0 else (np.nan, np.nan)
    avg_n = np.mean(n_list) if n_list else np.nan
    return {
        "IR": round(ls_sharpe, 2) if not np.isnan(ls_sharpe) else np.nan,
        "Sharpe": round(ls_sharpe, 2) if not np.isnan(ls_sharpe) else np.nan,
        "Exc": round(ann_exc, 1) if not np.isnan(ann_exc) else np.nan,
        "Vol": round(ls_vol, 1) if not np.isnan(ls_vol) else np.nan,
        "MDD": round(ls_mdd, 1) if not np.isnan(ls_mdd) else np.nan,
        "IC": round(ic, 3) if not np.isnan(ic) else np.nan,
        "pval": round(pval, 4) if not np.isnan(pval) else np.nan,
        "avg_n": round(avg_n, 1) if not np.isnan(avg_n) else np.nan,
    }
