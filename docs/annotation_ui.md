# Annotation UI

The repository includes a Gradio annotation interface for `TASK13_AUDIT` files.

## Launch

```powershell
python scripts/annotation_app.py `
  --data-root "E:\nlpas\paper verification\Paper Verify code data\My data\Extract" `
  --annotation-root artifacts/annotations/factors `
  --export-root artifacts/annotations/exports `
  --annotator-id agares `
  --host 127.0.0.1 `
  --port 7860
```

## What the UI supports

- filter by ticker, filing date, factor text, and confidence band
- compare model label vs human label
- save user labels and accepted labels
- export JSONL or CSV for downstream RL / preference workflows

## Input contract

The UI expects files shaped like:

`Extract/<TICKER>/<TICKER>_<MM-DD-YYYY>_<10-K|10-Q>_TASK13_AUDIT.json`

That matches the current `My data/Extract` snapshot.

