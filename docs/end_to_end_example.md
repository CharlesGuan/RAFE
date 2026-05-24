# End-to-End Example

This example starts from SEC filings and ends with `TASK13_AUDIT` sentiment outputs.

## 1. Install

```powershell
python -m pip install -r requirements.txt
python -m pip install -e .
```

Set a SEC user agent before downloading filings:

```powershell
$env:SEC_USER_AGENT = "your_name your_email@example.com"
```

## 2. Download filings

This command downloads the selected filings, saves raw HTML, extracts section text, and writes a manifest.

```powershell
rafe download-filings `
  --tickers AAPL,MSFT,NVDA `
  --forms 10-K `
  --start-date 2023-01-01 `
  --end-date 2024-12-31
```

Default outputs:

- raw HTML: `data/sec_filings_html/`
- section text: `data/MDA_Raw/`
- manifest: `data/sec_filings_manifest.csv`

## 3. Run Task 1.2

This command reads markdown filing text and writes `*_TASK12_EXTRACTIONS.json`.

```powershell
rafe extract-subfactors `
  --raw-root data/MDA_Raw `
  --out-root artifacts/pipeline_runs/stage1_task12 `
  --base-model Qwen/Qwen3-4B-Instruct `
  --miner-adapter artifacts/adapters/miner
```

If you already have a compatible server running, replace the model and adapter flags with `--base-url http://127.0.0.1:31000`.

## 4. Run Task 1.3

This command reads `TASK12` outputs and writes `*_TASK13_AUDIT.json`.

```powershell
rafe predict-sentiment `
  --task12-root artifacts/pipeline_runs/stage1_task12 `
  --out-root artifacts/pipeline_runs/stage2_task13 `
  --base-model Qwen/Qwen3-4B-Instruct `
  --auditor-adapter artifacts/adapters/auditor
```

If you already have a compatible server running, replace the model and adapter flags with `--base-url http://127.0.0.1:31001`.

## 5. Next steps

- Use `artifacts/pipeline_runs/stage2_task13/` as input to the annotation UI.
- Copy or merge the generated `*_TASK13_AUDIT.json` files into an `Extract/` tree if you want to build SFT or DPO datasets with the dataset builders.
