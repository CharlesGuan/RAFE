from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJ_ROOT = Path(__file__).resolve().parents[1]
if str(PROJ_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJ_ROOT))

from rafe.performance_utils import (
    DAILY_TEST_END,
    DAILY_TEST_START,
    DEFAULT_CACHE_DIR,
    DEFAULT_EXTRACT_ROOT,
    DEFAULT_METRICS_ROOT,
    DEFAULT_PRICE_PATH,
    MONTHLY_TEST_END,
    MONTHLY_TEST_START,
    PARENT_FACTORS,
    aggregate_factor_majority,
    apply_ic_filter_top_parents,
    apply_ic_filter_topk,
    available_model_names,
    build_filing_majority_vote,
    build_filing_two_step_vote,
    compute_filing_ls_daily,
    compute_filing_ls_monthly,
    load_or_compute_ic_caches,
    load_price_panel,
    load_selected_models,
    parse_factor_list,
    parse_model_list,
    run_daily,
    run_ls_daily,
    run_ls_monthly,
    run_monthly,
    forward_fill_v2,
)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Generate RAFE factor-level and filing-level performance metrics.")
    subparsers = parser.add_subparsers(dest="kind", required=True)

    filing = subparsers.add_parser("filing", help="Filing-level performance metrics.")
    filing.add_argument("--models", default="all", help="Comma-separated models, or `all`.")
    filing.add_argument("--aggregation", choices=["one-step", "two-step"], default="two-step")
    filing.add_argument("--frequency", choices=["daily", "monthly"], default="daily")
    filing.add_argument("--metrics-root", default=str(DEFAULT_METRICS_ROOT))
    filing.add_argument("--extract-root", default=str(DEFAULT_EXTRACT_ROOT))
    filing.add_argument("--prices-path", default=str(DEFAULT_PRICE_PATH))
    filing.add_argument("--cache-dir", default=str(DEFAULT_CACHE_DIR))
    filing.add_argument("--top-k", type=int, default=3)
    filing.add_argument("--test-start", default=None)
    filing.add_argument("--test-end", default=None)
    filing.add_argument("--output-csv", default=None)
    filing.add_argument("--output-json", default=None)

    factor = subparsers.add_parser("factor", help="Factor-level long-short performance metrics.")
    factor.add_argument("--models", default="all", help="Comma-separated models, or `all`.")
    factor.add_argument("--factors", default="all", help="Comma-separated parent factors, or `all`.")
    factor.add_argument("--frequency", choices=["daily", "monthly"], default="daily")
    factor.add_argument("--metrics-root", default=str(DEFAULT_METRICS_ROOT))
    factor.add_argument("--extract-root", default=str(DEFAULT_EXTRACT_ROOT))
    factor.add_argument("--prices-path", default=str(DEFAULT_PRICE_PATH))
    factor.add_argument("--test-start", default=None)
    factor.add_argument("--test-end", default=None)
    factor.add_argument("--output-csv", default=None)
    factor.add_argument("--output-json", default=None)
    return parser


def effective_test_window(frequency: str, start: str | None, end: str | None) -> tuple[str, str]:
    default_start = DAILY_TEST_START if frequency == "daily" else MONTHLY_TEST_START
    default_end = DAILY_TEST_END if frequency == "daily" else MONTHLY_TEST_END
    return start or default_start, end or default_end


def _serialize_value(value):
    if isinstance(value, (np.floating, float)):
        if np.isnan(value):
            return None
        return float(value)
    if isinstance(value, (np.integer, int)):
        return int(value)
    return value


def _write_outputs(df: pd.DataFrame, csv_path: str | None, json_path: str | None) -> None:
    if csv_path:
        out_csv = Path(csv_path)
        out_csv.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(out_csv, index=False)
        logging.info("Saved CSV: %s", out_csv)
    if json_path:
        out_json = Path(json_path)
        out_json.parent.mkdir(parents=True, exist_ok=True)
        records = [{key: _serialize_value(value) for key, value in row.items()} for row in df.to_dict(orient="records")]
        out_json.write_text(json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8")
        logging.info("Saved JSON: %s", out_json)


def run_factor_metrics(args) -> pd.DataFrame:
    test_start, test_end = effective_test_window(args.frequency, args.test_start, args.test_end)
    metrics_root = Path(args.metrics_root)
    extract_root = Path(args.extract_root)
    price_path = Path(args.prices_path)
    price_wide, trading_days = load_price_panel(price_path)
    models = parse_model_list(args.models)
    factors = parse_factor_list(args.factors)
    model_frames = load_selected_models(models, metrics_root=metrics_root, extract_root=extract_root, start=test_start, end=test_end)

    rows = []
    for model_name, frame in model_frames.items():
        for factor_name in factors:
            subset = frame[frame["parent"] == factor_name].copy()
            if subset.empty:
                rows.append({"model": model_name, "factor": factor_name, "frequency": args.frequency, "Sharpe": np.nan, "MDD": np.nan, "IR": np.nan, "Exc": np.nan, "Vol": np.nan, "IC": np.nan, "pval": np.nan, "avg_n": np.nan})
                continue
            agg = aggregate_factor_majority(subset)
            if args.frequency == "daily":
                metrics = run_ls_daily(agg, price_wide, trading_days, test_start=test_start, test_end=test_end)
            else:
                metrics = run_ls_monthly(agg, price_wide, trading_days, test_start=test_start, test_end=test_end)
            rows.append({"model": model_name, "factor": factor_name, "frequency": args.frequency, **metrics})
    return pd.DataFrame(rows)


def run_filing_metrics(args) -> pd.DataFrame:
    test_start, test_end = effective_test_window(args.frequency, args.test_start, args.test_end)
    metrics_root = Path(args.metrics_root)
    extract_root = Path(args.extract_root)
    price_path = Path(args.prices_path)
    cache_dir = Path(args.cache_dir)
    price_wide, trading_days = load_price_panel(price_path)
    models = parse_model_list(args.models)
    model_frames = load_selected_models(models, metrics_root=metrics_root, extract_root=extract_root, start=test_start, end=test_end)

    gpt_trainval = load_selected_models(["GPT Teacher"], metrics_root=metrics_root, extract_root=extract_root, start="2015-01-01", end="2023-12-31").get("GPT Teacher", pd.DataFrame())
    topk_subfactors, topk_parents = load_or_compute_ic_caches(
        cache_dir=cache_dir,
        gpt_frame=gpt_trainval,
        price_wide=price_wide,
        trading_days=trading_days,
        top_k=args.top_k,
    )

    rows = []
    for model_name, frame in model_frames.items():
        if args.aggregation == "one-step":
            filtered = apply_ic_filter_topk(frame, topk_subfactors)
            mv_frame = build_filing_majority_vote(filtered)
        else:
            filtered = apply_ic_filter_top_parents(frame, topk_parents)
            mv_frame = build_filing_two_step_vote(filtered)
        cp, sp = forward_fill_v2(mv_frame, trading_days, delay=1, test_start=test_start, test_end=test_end)
        if args.frequency == "daily":
            cohort_metrics = run_daily(cp, sp, price_wide, test_start=test_start, test_end=test_end)
            cohort_metrics["L/S"] = compute_filing_ls_daily(cp, sp, price_wide, test_start=test_start, test_end=test_end)
        else:
            cohort_metrics = run_monthly(cp, sp, price_wide, trading_days, test_start=test_start, test_end=test_end)
            cohort_metrics["L/S"] = compute_filing_ls_monthly(cp, sp, price_wide, trading_days, test_start=test_start, test_end=test_end)
        for cohort in ["Neg", "Neu", "Pos", "L/S"]:
            metrics = cohort_metrics.get(cohort, {})
            rows.append({"model": model_name, "aggregation": args.aggregation, "frequency": args.frequency, "cohort": cohort, **metrics})
    return pd.DataFrame(rows)


def main() -> None:
    args = build_arg_parser().parse_args()
    logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s")
    if args.kind == "factor":
        df = run_factor_metrics(args)
    else:
        df = run_filing_metrics(args)
    if df.empty:
        raise RuntimeError("No metric rows were produced.")
    with pd.option_context("display.max_columns", None, "display.width", 160):
        print(df.to_string(index=False))
    _write_outputs(df, getattr(args, "output_csv", None), getattr(args, "output_json", None))


if __name__ == "__main__":
    main()
