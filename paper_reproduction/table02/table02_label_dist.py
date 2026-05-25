"""
Table 2 (Appendix A, tab:label_dist_all) — Label distribution across splits.

Reproduces the full 5-class label distribution at the subfactor-event level
for every split and model.

Sources
-------
Train / Val / Test-GPT  : TASK13_AUDIT.json files in data/Extract/
Test learned models     : data/sft_inf.csv, dpo_inf.csv, grpo_inf.csv,
                          sft_inf_ttc.csv, dpo_inf_ttc.csv
GPT baseline (test)     : data/baseline_test_predictions.csv
LM (test)               : Loughran-McDonald dictionary scored on evidence_used
                          quotes from TASK13_AUDIT.json (one label per
                          factor-audit via majority polarity of concatenated
                          evidence quotes; VN and VP are absent by construction)

Split boundaries
----------------
Train      : report_date < 2021-06-01
Val        : 2021-06-01 <= report_date <= 2023-12-31
Test (GPT) : report_date >= 2024-01-01  (from TASK13 audits, all 62 tickers)
Test (learned models): all rows in inference CSVs (Jan 2024 – Jun 2025)

Verified: 2026-05-19
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import pandas as pd

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
_HERE = Path(__file__).resolve().parent
_REPRODUCE_ROOT = _HERE.parent
_LEGACY_DATA_DIR = _REPRODUCE_ROOT.parent / "data"
_PACKAGE_DATA_DIR = _REPRODUCE_ROOT / "data"
_ENV_DATA_DIR = os.getenv("RAFE_DATA_DIR")
DATA_DIR = Path(_ENV_DATA_DIR) if _ENV_DATA_DIR else (
    _PACKAGE_DATA_DIR if _PACKAGE_DATA_DIR.exists() else _LEGACY_DATA_DIR
)
EXTRACT_DIR = DATA_DIR / "Extract"

OUTPUT_DIR  = _HERE / "output"
OUTPUT_DIR.mkdir(exist_ok=True)

# Split boundaries
TRAIN_END = pd.Timestamp("2021-05-31")
VAL_START = pd.Timestamp("2021-06-01")
VAL_END   = pd.Timestamp("2023-12-31")
TEST_START = pd.Timestamp("2024-01-01")

LABELS = ["very_negative", "negative", "neutral", "positive", "very_positive"]
SHORT  = {"very_negative": "VN", "negative": "Neg", "neutral": "Neu",
          "positive": "Pos", "very_positive": "VP"}

# Paper values for comparison
PAPER = {
    "Train (GPT teacher)": {"Total": 7286, "VN": 22, "Neg": 2436, "Neu": 1879, "Pos": 2907, "VP": 42},
    "Val (GPT teacher)":   {"Total": 2843, "VN":  9, "Neg": 1001, "Neu":  757, "Pos": 1061, "VP": 15},
    "Test -- GPT teacher": {"Total": 1512, "VN":  3, "Neg":  521, "Neu":  410, "Pos":  563, "VP": 15},
    "Test -- SFT":         {"Total": 1037, "VN":  4, "Neg":  341, "Neu":  136, "Pos":  545, "VP": 11},
    "Test -- DPO":         {"Total": 1041, "VN":  3, "Neg":  331, "Neu":  125, "Pos":  571, "VP": 11},
    "Test -- GRPO":        {"Total": 1169, "VN":  1, "Neg":  388, "Neu":   90, "Pos":  677, "VP": 13},
    "Test -- SFT_TTC":      {"Total": 1179, "VN":  0, "Neg":  418, "Neu":   81, "Pos":  679, "VP":  1},
    "Test -- DPO_TTC":      {"Total": 1189, "VN":  0, "Neg":  438, "Neu":   90, "Pos":  660, "VP":  1},
    "Test -- GRPO_TTC":     {"Total": 1373, "VN":  0, "Neg":  477, "Neu":  123, "Pos":  772, "VP":  1},
}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def label_counts(series: pd.Series) -> dict:
    vc = series.value_counts()
    return {lbl: int(vc.get(lbl, 0)) for lbl in LABELS}


def make_row(name: str, counts: dict) -> dict:
    total = sum(counts.values())
    vn  = counts["very_negative"]
    neg = counts["negative"]
    neu = counts["neutral"]
    pos = counts["positive"]
    vp  = counts["very_positive"]
    pct = lambda n: round(100 * n / total, 1) if total else 0.0
    return {
        "Split / Model": name,
        "Total":      total,
        "VN":         vn,
        "VN (%)":     pct(vn),
        "Neg":        neg,
        "Neg (%)":    pct(neg),
        "Neu":        neu,
        "Neu (%)":    pct(neu),
        "Pos":        pos,
        "Pos (%)":    pct(pos),
        "VP":         vp,
        "VP (%)":     pct(vp),
        "VN+VP":      vn + vp,
        "VN+VP (%)":  pct(vn + vp),
    }


def load_task13(extract_dir: Path) -> pd.DataFrame:
    """Load all TASK13 audit records with a valid sentiment label."""
    rows = []
    for tdir in sorted(extract_dir.iterdir()):
        if not tdir.is_dir():
            continue
        for jf in tdir.glob("*_TASK13_AUDIT.json"):
            parts = jf.name.split("_")
            try:
                m, d, y = parts[1].split("-")
                filing_date = pd.Timestamp(f"{y}-{m}-{d}")
            except Exception:
                continue
            try:
                data = json.loads(jf.read_text(encoding="utf-8"))
            except Exception:
                continue
            for fa in data.get("factor_audits", []):
                lbl = (fa.get("audit_result") or {}).get("sentiment_label", "")
                if lbl in LABELS:
                    rows.append({"date": filing_date, "label": lbl})
    df = pd.DataFrame(rows)
    if not df.empty:
        df["date"] = pd.to_datetime(df["date"])
    return df


def load_inference(path: Path, label_col: str = "Signal") -> pd.Series:
    """Load a model inference CSV and return the label series (valid rows only)."""
    df = pd.read_csv(path)
    df = df.dropna(subset=[label_col])
    labels = df[label_col].str.strip()
    return labels[labels.isin(LABELS)]


def load_gpt_baseline_test(path: Path) -> pd.Series:
    """Load GPT baseline predictions for the test period (Jan 2024+)."""
    df = pd.read_csv(path, parse_dates=["parsed_report_date"])
    test = df[df["parsed_report_date"] >= TEST_START]
    return test["label"].dropna()


def load_lm_test(extract_dir: Path) -> dict:
    """Score TASK13 evidence quotes with LM dictionary for the test period.

    One label per factor-audit: concatenate all evidence_used quotes, score
    with LM, map polarity to negative/neutral/positive (no VN or VP).
    Returns counts dict suitable for make_row().
    """
    try:
        import pysentiment2 as ps
        lm = ps.LM()
    except ImportError:
        raise ImportError("pysentiment2 required: pip install pysentiment2")

    counts = {lbl: 0 for lbl in LABELS}
    for tdir in sorted(extract_dir.iterdir()):
        if not tdir.is_dir():
            continue
        for jf in sorted(tdir.glob("*_TASK13_AUDIT.json")):
            parts = jf.stem.split("_")
            try:
                m, d, y = parts[1].split("-")
                filing_date = pd.Timestamp(f"{y}-{m}-{d}")
            except Exception:
                continue
            if filing_date < TEST_START:
                continue
            try:
                data = json.loads(jf.read_text(encoding="utf-8"))
            except Exception:
                continue
            for fa in data.get("factor_audits", []):
                quotes = [
                    (ev.get("original_quote") or "").strip()
                    for ev in fa.get("evidence_used", [])
                ]
                combined = " ".join(q for q in quotes if q)
                if not combined:
                    continue
                tokens   = lm.tokenize(combined)
                score    = lm.get_score(tokens)
                polarity = score.get("Polarity", 0)
                label    = "positive" if polarity > 0 else (
                           "negative" if polarity < 0 else "neutral")
                counts[label] += 1
    return counts


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    print(f"Loading TASK13 audits from: {EXTRACT_DIR}")
    task13 = load_task13(EXTRACT_DIR)

    train_df = task13[task13["date"] <= TRAIN_END]
    val_df   = task13[(task13["date"] >= VAL_START) & (task13["date"] <= VAL_END)]
    test_gpt = task13[task13["date"] >= TEST_START]

    print("Scoring LM dictionary on test-period evidence quotes...")
    lm_counts = load_lm_test(EXTRACT_DIR)

    rows = [
        make_row("Train (GPT teacher)", label_counts(train_df["label"])),
        make_row("Val (GPT teacher)",   label_counts(val_df["label"])),
        make_row("Test -- LM",          lm_counts),
        make_row("Test -- GPT teacher", label_counts(test_gpt["label"])),
    ]

    grpo_ttc_path = DATA_DIR / "grpo_inf_ttc_overwrite.csv"
    if not grpo_ttc_path.exists():
        grpo_ttc_path = DATA_DIR / "grpo_inf_ttc.csv"

    inf_files = {
        "Test -- SFT":      DATA_DIR / "sft_inf.csv",
        "Test -- DPO":      DATA_DIR / "dpo_inf.csv",
        "Test -- GRPO":     DATA_DIR / "grpo_inf.csv",
        "Test -- SFT_TTC":  DATA_DIR / "sft_inf_ttc.csv",
        "Test -- DPO_TTC":  DATA_DIR / "dpo_inf_ttc.csv",
        "Test -- GRPO_TTC": grpo_ttc_path,
    }
    for name, path in inf_files.items():
        labels = load_inference(path)
        rows.append(make_row(name, label_counts(labels)))

    result = pd.DataFrame(rows)

    # -----------------------------------------------------------------------
    # Report
    # -----------------------------------------------------------------------
    print()
    print("=" * 120)
    print("Table 2: Label Distribution Across Splits")
    print("=" * 120)
    # Display with count (pct%) format matching paper
    display_cols = ["Split / Model", "Total",
                    "VN", "VN (%)", "Neg", "Neg (%)", "Neu", "Neu (%)",
                    "Pos", "Pos (%)", "VP", "VP (%)", "VN+VP", "VN+VP (%)"]
    print(result[display_cols].to_string(index=False))

    # Verify against paper
    print()
    print("=" * 95)
    print("Verification against paper values")
    print("=" * 95)
    fmt = "{:<28s}  {:>8s}  {:>8s}  {}"
    print(fmt.format("Row", "Computed", "Paper", "Match"))
    print("-" * 95)
    all_match = True
    for _, row in result.iterrows():
        name = row["Split / Model"]
        if name not in PAPER:
            continue
        paper_vals = PAPER[name]
        mismatches = []
        for col in ["Total", "VN", "Neg", "Neu", "Pos", "VP"]:
            computed_val = int(row[col])
            paper_val    = paper_vals[col]
            if computed_val != paper_val:
                mismatches.append(f"{col}: {computed_val} vs {paper_val}")
        if mismatches:
            all_match = False
            print(fmt.format(name, str(int(row["Total"])), str(paper_vals["Total"]),
                             "DIFF " + ", ".join(mismatches)))
        else:
            print(fmt.format(name, str(int(row["Total"])), str(paper_vals["Total"]), "OK"))

    print()
    print("All match:" if all_match else "Discrepancies found — review above.")

    # Save
    out_path = OUTPUT_DIR / "table02_label_dist.csv"
    result.to_csv(out_path, index=False)
    print(f"\nSaved: {out_path}")


if __name__ == "__main__":
    main()
