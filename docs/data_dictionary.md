# Data dictionary

## Source

[Walmart Recruiting – Store Sales Forecasting](https://www.kaggle.com/competitions/walmart-recruiting-store-sales-forecasting) (Kaggle).
The files live in `data/raw/`, are never modified, and are never committed (check the competition's terms before sharing them).

| File | Used | One row is | Key |
|---|---|---|---|
| `train.csv` | yes | one department in one store in one week | Store + Dept + Date |
| `features.csv` | yes | one store in one week | Store + Date |
| `stores.csv` | yes | one store | Store |
| `test.csv` | no | same as train, **without sales**, so it can't score a forecast | |
| `sampleSubmission.csv` | no | Kaggle's answer format | |

Raw format: booleans are `TRUE`/`FALSE`, missing values are `NA`, dates are `YYYY-MM-DD`.
Every date is the **Friday that ends the sales week** (the week covers the 7 days ending that Friday).

## Canonical dataset — `data/processed/canonical_sales.parquet`

Built by `python -m ml.data.pipeline --config configs/data.yaml`.
One row per store, department and week that has a sales record. Joins: train → features (Store + Date) → stores (Store).
Rows are never added or removed; missing weeks inside a series are **not** filled. Sorted by `store_id`, `department_id`, `date`.

| Column | Type | From | Meaning | Missing values |
|---|---|---|---|---|
| `date` | datetime | train.Date | Friday ending the sales week | never |
| `store_id` | int32 | train.Store | Store number (1–45) | never |
| `department_id` | int32 | train.Dept | Department number (81 distinct, anonymised) | never |
| `weekly_sales` | float64 | train.Weekly_Sales | **Target.** Department net sales for the week, US$. Can be negative (more returns than purchases) | never |
| `is_holiday` | bool | train.IsHoliday | Walmart's original flag, unchanged: the week **contains** Super Bowl, Labor Day, Thanksgiving or Christmas Day | never |
| `is_peak_shopping_week` | bool | derived | Ours: the week containing Thanksgiving, or the week ending Dec 18–24 (the pre-Christmas peak). Rules in `configs/data.yaml` | never |
| `is_negative_sales` | bool | derived | `weekly_sales < 0` | never |
| `temperature` | float64 | features | Average regional temperature, °F | none in sales period |
| `fuel_price` | float64 | features | Regional fuel price, $/gallon | none in sales period |
| `cpi` | float64 | features | Consumer price index (inflation) | none in sales period |
| `unemployment` | float64 | features | Regional unemployment rate, % | none in sales period |
| `markdown_1` … `markdown_5` | float64 | features | Promotional markdowns (anonymised types), $ | **missing before 2011-11-11** (not recorded, not zero); partly missing after |
| `store_type` | string | stores.Type | Store format A / B / C (anonymised; A = largest) | never |
| `store_size` | int64 | stores.Size | Store floor area, sq ft | never |

## Other outputs in `data/processed/`

| File | Contents |
|---|---|
| `splits.json` | Train / validation / test week boundaries (chronological 70/15/15) |
| `validation_report.json` | Every validation issue: code, severity, count, example rows (with CSV line numbers) |
| `processing_metadata.json` | Input file SHA-256 hashes, config, git commit, package versions, row counts, schema, split |

## Split (from the real data)

| Part | From | To | Weeks | Holidays inside |
|---|---|---|---|---|
| Train | 2010-02-05 | 2011-12-30 | 100 | all four, twice |
| Validation | 2012-01-06 | 2012-05-25 | 21 | Super Bowl |
| Test / Simulation | 2012-06-01 | 2012-10-26 | 22 | Labor Day |

Holiday-week performance is reported separately (weeks where `is_holiday` or `is_peak_shopping_week` is true),
because validation and test contain no Thanksgiving or Christmas.

## Validation rules

| Severity | Meaning | Checks |
|---|---|---|
| error — pipeline stops | data can't be used safely | missing columns; unreadable values; missing keys/sales; duplicate store-dept-week (or store-week, store); dates not on one weekly grid; sales row with no features row or unknown store; store size ≤ 0 |
| warning — recorded | suspicious but usable | negative sales; `IsHoliday` differs between train and features (train wins); feature values outside plausible ranges; negative markdowns; missing temperature/fuel/CPI/unemployment; unknown store type; weeks with no sales in any store |
| info — recorded | facts worth knowing | zero sales; series with internal gaps; series under 10 weeks; missing markdowns; extra columns |

## Known facts (from the data report)

- 143 weeks, 45 stores, 81 departments, 3,331 series (not every store has every department).
- 2,660 series are complete; 605 have internal gaps; 164 have fewer than 10 weeks. Complete series carry 99.1% of sales.
- 1,285 negative rows (0.3%), median −$13; Dept 47 is 39% negative. 73 rows are exactly zero.
- Within a series, sales correlate 0.48 with last week and 0.81 with the same week last year.
