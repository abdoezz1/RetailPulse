# RetailPulse

RetailPulse is an end-to-end machine learning and MLOps platform for retail demand forecasting:
weekly sales per store and department, with experiment tracking, a model registry, a production
simulation, monitoring and automated retraining. See `Main Plan.md` for the full specification.

**Status:** Milestone 1 — data preparation.

## Setup

Requires Python 3.11+.

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    macOS/Linux: source .venv/bin/activate
pip install -e ".[dev]"
```

Download the Kaggle data into `data/raw/` (steps in [data/README.md](data/README.md)).

## Build the dataset

```bash
python -m ml.data.pipeline --config configs/data.yaml
```

This validates the raw files, builds `data/processed/canonical_sales.parquet`, and writes the split,
the validation report and processing metadata next to it. The schema and rules are in
[docs/data_dictionary.md](docs/data_dictionary.md).

## Explore the data

```bash
pip install -e ".[notebooks]"
python -m ipykernel install --user --name retailpulse --display-name "RetailPulse (.venv)"
```

Open `notebooks/01_data_exploration.ipynb` in VS Code, choose the **RetailPulse (.venv)** kernel and
run all cells: the table itself (searchable), the series × weeks grid, and interactive charts.

## Tests and linting

```bash
pytest
ruff check .
```

Tests use small synthetic data. `tests/test_real_data.py` also runs against the real files when
they are present in `data/raw/`, and is skipped otherwise.
