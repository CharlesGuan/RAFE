# Performance Metrics

This repo exposes a public CLI for factor-level and filing-level performance metrics.

## Filing-level metrics

The filing-level command reproduces the IC-selected cohort workflow.

- `--aggregation one-step`: top-K subfactors per ticker, then direct filing-level majority vote
- `--aggregation two-step`: top-K parent factors per ticker, then parent-level vote followed by filing-level vote

Daily example:

```powershell
rafe performance filing `
  --models all `
  --aggregation two-step `
  --frequency daily `
  --metrics-root "path/to/your_metrics_root" `
  --extract-root "path/to/your_extract_root" `
  --prices-path "path/to/your_daily_prices.csv"
```

Monthly example:

```powershell
rafe performance filing `
  --models GPT Teacher,SFT,DPO,GRPO `
  --aggregation one-step `
  --frequency monthly `
  --metrics-root "path/to/your_metrics_root" `
  --extract-root "path/to/your_extract_root" `
  --prices-path "path/to/your_daily_prices.csv"
```

Optional outputs:

- `--output-csv path/to/output.csv`
- `--output-json path/to/output.json`

## Factor-level metrics

The factor-level command computes long-short metrics for each parent factor.

Daily example:

```powershell
rafe performance factor `
  --models all `
  --factors all `
  --frequency daily `
  --metrics-root "path/to/your_metrics_root" `
  --extract-root "path/to/your_extract_root" `
  --prices-path "path/to/your_daily_prices.csv"
```

Monthly example:

```powershell
rafe performance factor `
  --models GPT Teacher,SFT,DPO,GRPO `
  --factors ai_infrastructure_cycle,tech_infra_platforms `
  --frequency monthly `
  --metrics-root "path/to/your_metrics_root" `
  --extract-root "path/to/your_extract_root" `
  --prices-path "path/to/your_daily_prices.csv"
```

## Inputs

`metrics-root` is the directory that holds model inference CSVs such as:

- `sft_inf.csv`
- `dpo_inf.csv`
- `grpo_inf.csv`
- `sft_inf_ttc.csv`
- `dpo_inf_ttc.csv`
- `grpo_inf_ttc.csv` or `grpo_inf_ttc_overwrite.csv`

`extract-root` is used for:

- GPT Teacher metrics from `*_TASK13_AUDIT.json`
- LM metrics from filing evidence quotes
- IC cache construction for filing-level selection

`prices-path` should point to the daily adjusted-close panel used for forward returns and rebalancing.
