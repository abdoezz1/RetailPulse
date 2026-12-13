# RetailPulse — instructions for Claude Code

Read this file and `Main Plan.md` (the full specification) before changing anything.

## Project

End-to-end retail demand forecasting and MLOps platform: weekly sales per store-department,
trained on the Walmart Store Sales Forecasting dataset (Kaggle), with experiment tracking,
model registry, a production-simulation engine, monitoring, and automated retraining.
The ML lifecycle comes first; the dashboard is built around it later.

## Current milestone

**Milestone 1 — Dataset exploration and preparation.** Implement only this milestone.
Backend, frontend, Docker, MLflow, DVC and Prefect come in later milestones; do not add them early.

## Repository layout (only what exists so far)

```
configs/data.yaml            data pipeline configuration (paths, split, holiday rules)
data/raw/                    original Kaggle CSVs — READ ONLY, never committed
data/processed/              pipeline outputs — regenerated, never edited by hand, never committed
docs/data_dictionary.md      canonical dataset schema
ml/data/ingestion/           load raw CSVs with explicit schemas
ml/data/validation/          data-quality checks -> ValidationReport
ml/data/preprocessing/       canonical dataset + chronological split
ml/data/pipeline.py          end-to-end data pipeline (CLI)
tests/                       pytest suite (synthetic fixtures; real-data tests skip if data is absent)
notebooks/                   exploration only; read data/processed, never hold pipeline logic
```

Notebook outputs contain rows of the Kaggle data: clear outputs before committing a notebook.

## Environment

- Python virtual env in `.venv` (Windows: `.venv\Scripts\python`). Dependencies are pinned in `pyproject.toml`.
- Install: `pip install -e ".[dev]"`.
- Run the data pipeline: `python -m ml.data.pipeline --config configs/data.yaml`.
- Tests: `pytest`. Lint/format: `ruff check .` and `ruff format .`.
- Local machine handles the data (~18 MB) and normal training. Google Colab is only for heavy jobs
  (large tuning, many SARIMA fits, deep learning); notebooks there must `pip install` this repo, not copy code.

## Data facts (verified from the raw files)

- 143 weekly periods, 2010-02-05 → 2012-10-26; every date is a Friday ending the sales week.
- 45 stores, 81 departments, 3,331 store-department **series** (not every store has every dept).
- `test.csv` and `sampleSubmission.csv` have no sales and are not used.
- 605 series have missing weeks inside their span; 164 have fewer than 10 weeks.
- Markdowns exist only from 2011-11-11. CPI/Unemployment are complete inside the sales period.
- Walmart's `IsHoliday` marks the week *containing* the holiday date; for Christmas that is the week
  *after* the shopping peak.

## Decisions already made (do not change silently)

1. **Raw data is never modified.** All transformations produce new files in `data/processed/`.
2. **Never silently delete rows.** Validation records problems; error-level problems stop the pipeline.
3. **Negative weekly sales are kept as-is** (they are net returns) and flagged with `is_negative_sales`.
   Model forecasts are stored as produced (may be negative); they are clipped to >= 0 only where they
   feed inventory planning.
4. **Holiday flags:** `is_holiday` is Walmart's original flag, unchanged ("week contains a holiday date").
   `is_peak_shopping_week` is ours: Thanksgiving week + the week ending Dec 18–24, computed by rule.
   Holiday-week metrics are reported separately on weeks where either flag is true.
5. **Markdowns are included**, left missing (NaN) before they start — never filled with 0.
   Experiments will compare with/without markdowns. Markdowns are treated as known at forecast time
   (planned promotions).
6. **Missing weeks inside a series are not filled.** The canonical table has only observed rows.
7. **Chronological split by week, 70/15/15:** Train 2010-02-05 → 2011-12-30 (100 wk),
   Validation 2012-01-06 → 2012-05-25 (21 wk), Test/Simulation 2012-06-01 → 2012-10-26 (22 wk).
8. **Main metric WAPE**; also MAE, RMSE, MASE. Never MAPE as the main metric.

## Data-leakage rules

- Never split randomly. Splits are by date only.
- A feature for target week *t* may only use data from weeks strictly before *t*, except values known
  in advance (calendar, holiday flags, store attributes, planned markdowns).
- Lags and rolling windows are computed **by date within each series**, never by row position
  (gaps would silently shift them). Rolling windows end at *t-1*.
- External features without advance knowledge (temperature, fuel price, CPI, unemployment) use their
  last value known at forecast time.
- Anything fitted to data (imputation values, scalers, encodings) is fitted on the training period only.
- Model selection uses validation; the test period is for the final check and the simulation.

## Engineering rules

- Inspect existing code and the actual data before changing behaviour. Do not invent dataset columns.
- Type hints and clear interfaces; avoid unnecessary abstractions and dependencies.
- Configuration lives in `configs/`, not in code. Secrets live in `.env` (never committed).
- Write tests for business logic, especially leakage and split correctness.
- Run `pytest` and `ruff check .` before declaring a task done; never claim success without running them.
- Update this file and `docs/` when architecture or decisions change.
- Never silently change model-promotion, monitoring, or data-handling rules.
