"""Dataset quality analysis utilities for the MP268 project."""

from pathlib import Path
import json
import pandas as pd


def load_csv(path):
    """Load a CSV dataset after checking the file."""
    path = Path(path)

    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")

    if path.suffix.lower() != ".csv":
        raise ValueError("Expected a CSV file.")

    return pd.read_csv(path)


def dataset_shape(df):
    """Return number of rows and columns."""
    return {
        "rows": int(df.shape[0]),
        "columns": int(df.shape[1]),
    }


def missing_value_summary(df):
    """Return missing-value counts and percentages."""
    counts = df.isnull().sum()
    percentages = df.isnull().mean() * 100

    return pd.DataFrame({
        "missing_count": counts,
        "missing_percentage": percentages.round(2),
    })


def duplicate_summary(df):
    """Return duplicate row count and percentage."""
    count = int(df.duplicated().sum())
    percentage = (count / len(df) * 100) if len(df) else 0

    return {
        "duplicate_count": count,
        "duplicate_percentage": round(percentage, 2),
    }


def column_summary(df):
    """Generate summary information for every column."""
    summary = {}

    for column in df.columns:
        summary[column] = {
            "dtype": str(df[column].dtype),
            "unique_values": int(df[column].nunique(dropna=True)),
            "missing_values": int(df[column].isnull().sum()),
        }

    return summary


def constant_columns(df):
    """Identify columns that contain only one value."""
    return [
        column
        for column in df.columns
        if df[column].nunique(dropna=False) <= 1
    ]


def high_missing_columns(df, threshold=0.50):
    """Identify columns exceeding the missing-value threshold."""
    if not 0 <= threshold <= 1:
        raise ValueError("Threshold must be between 0 and 1.")

    ratios = df.isnull().mean()

    return [
        column
        for column in ratios.index
        if ratios[column] > threshold
    ]


def numeric_summary(df):
    """Return descriptive statistics for numeric data."""
    numeric = df.select_dtypes(include="number")

    if numeric.empty:
        return {}

    return numeric.describe().to_dict()


def categorical_summary(df, max_categories=10):
    """Summarize categorical variables."""
    categorical = df.select_dtypes(exclude="number")
    result = {}

    for column in categorical.columns:
        counts = categorical[column].value_counts(dropna=False)

        result[column] = {
            "total_categories": int(categorical[column].nunique()),
            "top_values": counts.head(max_categories).to_dict(),
        }

    return result


def detect_outliers_iqr(df):
    """Identify potential numeric outliers using IQR."""
    result = {}

    numeric = df.select_dtypes(include="number")

    for column in numeric.columns:
        series = numeric[column].dropna()

        if series.empty:
            result[column] = 0
            continue

        q1 = series.quantile(0.25)
        q3 = series.quantile(0.75)
        iqr = q3 - q1

        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr

        count = int(((series < lower) | (series > upper)).sum())

        result[column] = count

    return result


def generate_quality_report(df):
    """Generate a comprehensive dataset quality report."""
    return {
        "dataset_shape": dataset_shape(df),
        "missing_values": missing_value_summary(df).to_dict(),
        "duplicates": duplicate_summary(df),
        "columns": column_summary(df),
        "constant_columns": constant_columns(df),
        "high_missing_columns": high_missing_columns(df),
        "numeric_summary": numeric_summary(df),
        "categorical_summary": categorical_summary(df),
        "potential_outliers": detect_outliers_iqr(df),
    }


def save_quality_report(report, output_path):
    """Save a quality report as JSON."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with output_path.open("w", encoding="utf-8") as file:
        json.dump(report, file, indent=4, default=str)


def print_quality_report(report):
    """Display a readable dataset quality report."""
    print("\nDATA QUALITY REPORT")
    print("=" * 40)

    print("Dataset Shape:", report["dataset_shape"])
    print("Duplicates:", report["duplicates"])

    print("\nConstant Columns:")
    print(report["constant_columns"])

    print("\nHigh Missing Columns:")
    print(report["high_missing_columns"])

    print("\nPotential Outliers:")
    print(report["potential_outliers"])

    print("=" * 40)


def analyze_dataset(path, output_path=None):
    """Load, analyze and optionally save a quality report."""
    df = load_csv(path)
    report = generate_quality_report(df)

    print_quality_report(report)

    if output_path:
        save_quality_report(report, output_path)

    return report
