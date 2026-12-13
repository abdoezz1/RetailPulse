import pandas as pd

from ml.data.ingestion.loader import RawTables
from ml.data.validation import validate_raw


def _validate(frames: dict[str, pd.DataFrame]):
    return validate_raw(RawTables(**frames))


def test_clean_data_has_no_errors(raw_tables):
    result = validate_raw(raw_tables)
    assert not result.report.has_errors
    assert result.tables is not None
    # Known, accepted facts are reported, not treated as errors.
    assert {"negative_sales", "series_gaps", "markdown_missing"} <= result.report.codes()
    assert result.report.status == "passed_with_warnings"


def test_negative_sales_are_a_warning_not_an_error(raw_tables):
    report = validate_raw(raw_tables).report
    (issue,) = [i for i in report.issues if i.code == "negative_sales"]
    assert issue.severity == "warning"
    assert issue.count == 1
    assert issue.examples[0]["Weekly_Sales"] == -25.5


def test_validation_does_not_modify_input(raw_tables):
    before = {k: getattr(raw_tables, k).copy() for k in ("train", "features", "stores")}
    validate_raw(raw_tables)
    for k, df in before.items():
        pd.testing.assert_frame_equal(getattr(raw_tables, k), df)


def test_missing_column_is_an_error(raw_frames):
    raw_frames["train"] = raw_frames["train"].drop(columns=["Weekly_Sales"])
    result = _validate(raw_frames)
    assert "missing_columns" in result.report.codes()
    assert result.report.has_errors
    assert result.tables is None


def test_unreadable_sales_value_is_reported_with_its_line(raw_frames):
    raw_frames["train"].loc[4, "Weekly_Sales"] = "abc"
    report = _validate(raw_frames).report
    (issue,) = [i for i in report.issues if i.code == "invalid_values"]
    assert issue.severity == "error"
    assert issue.examples[0] == {"csv_line": 6, "Weekly_Sales": "abc"}


def test_invalid_date_is_an_error(raw_frames):
    raw_frames["train"].loc[0, "Date"] = "2010-13-45"
    assert "invalid_values" in _validate(raw_frames).report.codes()


def test_missing_sales_value_is_an_error(raw_frames):
    raw_frames["train"].loc[2, "Weekly_Sales"] = "NA"
    assert "missing_required_values" in _validate(raw_frames).report.codes()


def test_duplicate_store_dept_week_is_an_error(raw_frames):
    train = raw_frames["train"]
    raw_frames["train"] = pd.concat([train, train.iloc[[0]]], ignore_index=True)
    report = _validate(raw_frames).report
    (issue,) = [i for i in report.issues if i.code == "duplicate_rows"]
    assert issue.count == 1 and issue.severity == "error"


def test_sales_row_without_features_is_an_error(raw_frames):
    raw_frames["features"] = raw_frames["features"].iloc[1:].reset_index(drop=True)
    assert "missing_features" in _validate(raw_frames).report.codes()


def test_unknown_store_is_an_error(raw_frames):
    raw_frames["stores"] = raw_frames["stores"].iloc[:1]
    assert "unknown_store" in _validate(raw_frames).report.codes()


def test_holiday_flag_mismatch_is_a_warning(raw_frames):
    raw_frames["features"].loc[0, "IsHoliday"] = "TRUE"
    report = _validate(raw_frames).report
    issue = next(i for i in report.issues if i.code == "holiday_flag_mismatch")
    assert issue.severity == "warning"
    assert not report.has_errors


def test_dates_not_on_a_weekly_grid_are_an_error(raw_frames):
    raw_frames["train"].loc[0, "Date"] = "2010-11-06"  # a Saturday
    assert "irregular_dates" in _validate(raw_frames).report.codes()


def test_out_of_range_feature_is_a_warning(raw_frames):
    raw_frames["features"].loc[0, "Unemployment"] = "250"
    report = _validate(raw_frames).report
    assert "out_of_range" in report.codes()
    assert not report.has_errors


def test_non_positive_store_size_is_an_error(raw_frames):
    raw_frames["stores"].loc[0, "Size"] = "0"
    assert "invalid_store_size" in _validate(raw_frames).report.codes()


def test_report_is_json_ready(raw_tables):
    import json

    json.dumps(validate_raw(raw_tables).report.to_dict())
