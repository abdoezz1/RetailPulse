"""End-to-end data pipeline: load -> validate -> canonical table -> chronological split -> save.

Usage:
    python -m ml.data.pipeline --config configs/data.yaml

Outputs (in the configured processed directory):
    canonical_sales.parquet    the canonical table (see docs/data_dictionary.md)
    splits.json                train / validation / test week boundaries
    validation_report.json     every issue found, with counts and example rows
    processing_metadata.json   inputs (with SHA-256), config, code version, row counts, schema

If validation finds an error, only the validation report is written and the run fails.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import platform
import subprocess
import sys
from dataclasses import dataclass
from datetime import UTC, datetime
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

from ml.data.ingestion.loader import load_raw_tables
from ml.data.preprocessing.calendar import PeakWeekRules
from ml.data.preprocessing.canonical import CANONICAL_SCHEMA, SERIES_KEYS, build_canonical
from ml.data.preprocessing.split import SplitBoundaries, compute_split
from ml.data.validation.report import ValidationReport
from ml.data.validation.validator import validate_raw

log = logging.getLogger("ml.data.pipeline")

PIPELINE_VERSION = "1.0"


class DataValidationError(RuntimeError):
    def __init__(self, report: ValidationReport, report_path: Path):
        errors = report.by_severity("error")
        lines = "\n".join(f"  - [{i.table}] {i.message}" for i in errors)
        super().__init__(
            f"Data validation failed ({len(errors)} errors). See {report_path}\n{lines}"
        )
        self.report = report


@dataclass(frozen=True)
class DataConfig:
    raw_dir: Path
    processed_dir: Path
    raw_files: dict[str, str]
    outputs: dict[str, str]
    split: dict[str, float]
    peak_rules: PeakWeekRules
    source: dict[str, Any]

    @classmethod
    def from_yaml(cls, path: Path, root: Path | None = None) -> DataConfig:
        cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
        root = root or Path.cwd()
        return cls(
            raw_dir=root / cfg["paths"]["raw_dir"],
            processed_dir=root / cfg["paths"]["processed_dir"],
            raw_files=dict(cfg["raw_files"]),
            outputs=dict(cfg["outputs"]),
            split={k: float(v) for k, v in cfg["split"].items()},
            peak_rules=PeakWeekRules.from_config(cfg.get("peak_shopping_weeks", {})),
            source=cfg,
        )


@dataclass(frozen=True)
class PipelineResult:
    canonical: pd.DataFrame
    split: SplitBoundaries
    report: ValidationReport
    output_paths: dict[str, Path]


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _git_state() -> dict[str, Any]:
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True
        ).stdout.strip()
        dirty = bool(
            subprocess.run(
                ["git", "status", "--porcelain"], capture_output=True, text=True, check=True
            ).stdout.strip()
        )
        return {"commit": commit, "uncommitted_changes": dirty}
    except (OSError, subprocess.CalledProcessError):
        return {"commit": None, "uncommitted_changes": None}


def _package_versions() -> dict[str, str | None]:
    out: dict[str, str | None] = {"python": platform.python_version()}
    for pkg in ("pandas", "numpy", "pyarrow", "pyyaml"):
        try:
            out[pkg] = version(pkg)
        except PackageNotFoundError:
            out[pkg] = None
    return out


def _write_json(path: Path, data: dict[str, Any]) -> None:
    path.write_text(json.dumps(data, indent=2, default=str), encoding="utf-8")


def run_data_pipeline(config: DataConfig) -> PipelineResult:
    started = datetime.now(UTC)
    config.processed_dir.mkdir(parents=True, exist_ok=True)
    out = {k: config.processed_dir / v for k, v in config.outputs.items()}
    raw_paths = {k: config.raw_dir / v for k, v in config.raw_files.items()}

    log.info("Loading raw files from %s", config.raw_dir)
    raw_hashes_before = {k: _sha256(p) for k, p in raw_paths.items() if p.is_file()}
    raw = load_raw_tables(config.raw_dir, config.raw_files)

    log.info("Validating")
    result = validate_raw(raw)
    _write_json(out["validation_report"], result.report.to_dict())
    for issue in result.report.issues:
        log.log(
            logging.ERROR if issue.severity == "error" else logging.INFO,
            "[%s] %s: %s",
            issue.severity,
            issue.table,
            issue.message,
        )
    if result.report.has_errors or result.tables is None:
        raise DataValidationError(result.report, out["validation_report"])

    log.info("Building canonical table")
    canonical = build_canonical(result.tables, config.peak_rules)

    split = compute_split(
        canonical["date"],
        config.split["train_fraction"],
        config.split["validation_fraction"],
        config.split["test_fraction"],
    )
    log.info(
        "Split: train %s..%s (%d wk), validation %s..%s (%d wk), test %s..%s (%d wk)",
        split.train_start.date(),
        split.train_end.date(),
        split.train_weeks,
        split.validation_start.date(),
        split.validation_end.date(),
        split.validation_weeks,
        split.test_start.date(),
        split.test_end.date(),
        split.test_weeks,
    )

    canonical.to_parquet(out["canonical"], index=False)
    _write_json(out["splits"], split.to_dict())

    raw_hashes_after = {k: _sha256(p) for k, p in raw_paths.items()}
    if raw_hashes_after != raw_hashes_before:  # defensive: this pipeline must never touch raw data
        raise RuntimeError("Raw data files changed during the pipeline run")

    metadata = {
        "pipeline": "ml.data.pipeline",
        "pipeline_version": PIPELINE_VERSION,
        "started_at": started.isoformat(),
        "finished_at": datetime.now(UTC).isoformat(),
        "code": _git_state(),
        "environment": _package_versions(),
        "config": config.source,
        "inputs": {
            k: {"path": str(p), "sha256": raw_hashes_after[k], "rows": len(getattr(raw, k))}
            for k, p in raw_paths.items()
        },
        "outputs": {k: str(p) for k, p in out.items()},
        "canonical": {
            "rows": len(canonical),
            "weeks": int(canonical["date"].nunique()),
            "series": int(canonical.groupby(SERIES_KEYS).ngroups),
            "stores": int(canonical["store_id"].nunique()),
            "departments": int(canonical["department_id"].nunique()),
            "date_range": [
                canonical["date"].min().strftime("%Y-%m-%d"),
                canonical["date"].max().strftime("%Y-%m-%d"),
            ],
            "negative_sales_rows": int(canonical["is_negative_sales"].sum()),
            "peak_shopping_weeks": sorted(
                canonical.loc[canonical["is_peak_shopping_week"], "date"]
                .dt.strftime("%Y-%m-%d")
                .unique()
                .tolist()
            ),
            "schema": CANONICAL_SCHEMA,
        },
        "split": split.to_dict(),
        "validation_status": result.report.status,
    }
    _write_json(out["metadata"], metadata)
    log.info("Wrote %d rows to %s", len(canonical), out["canonical"])
    return PipelineResult(canonical, split, result.report, out)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build the canonical RetailPulse sales dataset.")
    parser.add_argument("--config", type=Path, default=Path("configs/data.yaml"))
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    try:
        run_data_pipeline(DataConfig.from_yaml(args.config))
    except (DataValidationError, FileNotFoundError) as exc:
        log.error("%s", exc)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
