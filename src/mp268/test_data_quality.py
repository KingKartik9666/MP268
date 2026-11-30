"""Tests for MP268 data quality utilities."""

import pandas as pd

from mp268.data_quality import (
    dataset_shape,
    duplicate_summary,
    constant_columns,
    high_missing_columns,
    detect_outliers_iqr,
    generate_quality_report,
)


def test_dataset_shape():
    df = pd.DataFrame({
        "sales": [10, 20, 30],
        "quantity": [1, 2, 3],
    })

    result = dataset_shape(df)

    assert result["rows"] == 3
    assert result["columns"] == 2


def test_duplicate_summary():
    df = pd.DataFrame({
        "sales": [10, 20, 20],
    })

    result = duplicate_summary(df)

    assert result["duplicate_count"] == 1


def test_constant_columns():
    df = pd.DataFrame({
        "sales": [10, 20, 30],
        "constant": [1, 1, 1],
    })

    result = constant_columns(df)

    assert "constant" in result


def test_high_missing_columns():
    df = pd.DataFrame({
        "sales": [10, None, None, None],
        "quantity": [1, 2, 3, 4],
    })

    result = high_missing_columns(df, 0.5)

    assert "sales" in result


def test_outlier_detection():
    df = pd.DataFrame({
        "sales": [10, 11, 12, 13, 1000],
    })

    result = detect_outliers_iqr(df)

    assert result["sales"] >= 1


def test_quality_report():
    df = pd.DataFrame({
        "sales": [10, 20, 30],
        "category": ["A", "B", "C"],
    })

    report = generate_quality_report(df)

    assert "dataset_shape" in report
    assert "duplicates" in report
    assert "numeric_summary" in report
    assert "categorical_summary" in report
