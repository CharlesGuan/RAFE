# Data Layout Required by Reproduction Scripts

Scripts in this folder expect a `data/` directory at this folder's root
(`paper_reproduction/data/`) with the following structure:

```
data/
├── Extract/                              ← SEC filing evidence (TASK12 + TASK13 JSONs)
│   ├── AAPL/
│   │   ├── AAPL_<date>_<form>_TASK12_EXTRACTIONS.json
│   │   ├── AAPL_<date>_<form>_TASK13_AUDIT.json
│   │   └── ...
│   ├── MSFT/
│   └── ... (62 ticker subdirs total for full taxonomy; 49 with complete Stage 2)
├── dpo_train.jsonl                       ← DPO/SFT training split manifest for Table 1
├── daily_prices_2015_2026.csv            ← adjusted-close panel, wide format
│                                           (rows=dates, cols=tickers)
├── baseline_test_predictions.csv         ← GPT teacher test-period predictions
├── sft_inf.csv                           ← SFT model inference output
├── dpo_inf.csv                           ← DPO model inference output
├── grpo_inf.csv                          ← GRPO model inference output
├── sft_inf_ttc.csv                       ← SFT + TTC
├── dpo_inf_ttc.csv                       ← DPO + TTC
└── grpo_inf_ttc_overwrite.csv            ← GRPO + TTC (1,373 rows, all 14 factors)
```

## Source

The Extract tree and model inference CSVs are released as a Hugging Face
dataset for the RAFE project. See the main repo README for the dataset
download command.

For local testing, you can also place model inference CSVs anywhere and
update the paths in `utils.py` (`DATA_DIR`). `table01_splits.py` first looks
for `paper_reproduction/data/dpo_train.jsonl` and falls back to the legacy
`../rl-sentiment-shivam/.../dpo_train.jsonl` path if it exists.

As a lightweight override, you can set `RAFE_DATA_DIR` to an existing data
directory and `RAFE_DPO_TRAIN` to a specific training manifest path.

## Fama-French factor data

Tables 15–18 fetch Ken French daily / monthly factor files automatically
via `pandas_datareader`. No manual download needed; first run requires
internet access.

## Anonymous data note

This folder is part of an anonymous review package. Tickers in the
universe are the standard S&P 500 IT-sector constituents; no proprietary
or non-public data is required.
