"""Visualization utilities for the MP268 project."""

from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt


def create_output_directory(path):
    """Create the visualization directory."""
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path


def plot_actual_predicted(actual, predicted, output_dir="reports/figures"):
    """Plot actual values against predictions."""
    actual = np.asarray(actual)
    predicted = np.asarray(predicted)

    if actual.shape != predicted.shape:
        raise ValueError("Array shapes must match.")

    output_dir = create_output_directory(output_dir)

    fig, ax = plt.subplots(figsize=(8, 6))
    ax.scatter(actual, predicted, alpha=0.7)

    low = min(actual.min(), predicted.min())
    high = max(actual.max(), predicted.max())

    ax.plot([low, high], [low, high], linestyle="--")

    ax.set_title("Actual vs Predicted Sales")
    ax.set_xlabel("Actual Sales")
    ax.set_ylabel("Predicted Sales")
    ax.grid(True)

    fig.tight_layout()
    fig.savefig(output_dir / "actual_predicted.png")
    plt.close(fig)


def plot_residuals(actual, predicted, output_dir="reports/figures"):
    """Plot residuals against predicted values."""
    actual = np.asarray(actual)
    predicted = np.asarray(predicted)

    if actual.shape != predicted.shape:
        raise ValueError("Array shapes must match.")

    output_dir = create_output_directory(output_dir)
    errors = actual - predicted

    fig, ax = plt.subplots(figsize=(8, 6))
    ax.scatter(predicted, errors, alpha=0.7)
    ax.axhline(0, linestyle="--")

    ax.set_title("Residual Plot")
    ax.set_xlabel("Predicted Sales")
    ax.set_ylabel("Residual")
    ax.grid(True)

    fig.tight_layout()
    fig.savefig(output_dir / "residuals.png")
    plt.close(fig)


def plot_error_histogram(actual, predicted, output_dir="reports/figures"):
    """Plot prediction error distribution."""
    actual = np.asarray(actual)
    predicted = np.asarray(predicted)

    if actual.shape != predicted.shape:
        raise ValueError("Array shapes must match.")

    output_dir = create_output_directory(output_dir)
    errors = actual - predicted

    fig, ax = plt.subplots(figsize=(8, 6))
    ax.hist(errors, bins=30)

    ax.set_title("Prediction Error Distribution")
    ax.set_xlabel("Prediction Error")
    ax.set_ylabel("Frequency")

    fig.tight_layout()
    fig.savefig(output_dir / "error_distribution.png")
    plt.close(fig)


def plot_model_comparison(results, metric="RMSE", output_dir="reports/figures"):
    """Compare models using a bar chart."""
    if not results:
        raise ValueError("Results cannot be empty.")

    models = list(results.keys())

    if any(metric not in results[name] for name in models):
        raise KeyError(f"Metric {metric} is missing.")

    values = [results[name][metric] for name in models]

    output_dir = create_output_directory(output_dir)

    fig, ax = plt.subplots(figsize=(9, 6))
    ax.bar(models, values)

    ax.set_title(f"Model Comparison: {metric}")
    ax.set_ylabel(metric)
    ax.set_xlabel("Model")
    ax.tick_params(axis="x", rotation=30)
    ax.grid(axis="y")

    fig.tight_layout()
    fig.savefig(output_dir / f"comparison_{metric.lower()}.png")
    plt.close(fig)


def plot_sales_trend(dates, sales, output_dir="reports/figures"):
    """Plot sales over a timeline."""
    dates = np.asarray(dates)
    sales = np.asarray(sales)

    if dates.shape != sales.shape:
        raise ValueError("Dates and sales shapes must match.")

    output_dir = create_output_directory(output_dir)

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(dates, sales)

    ax.set_title("Sales Trend")
    ax.set_xlabel("Date")
    ax.set_ylabel("Sales")
    ax.grid(True)

    fig.tight_layout()
    fig.savefig(output_dir / "sales_trend.png")
    plt.close(fig)


def plot_absolute_error(actual, predicted, output_dir="reports/figures"):
    """Plot absolute error per observation."""
    actual = np.asarray(actual)
    predicted = np.asarray(predicted)

    if actual.shape != predicted.shape:
        raise ValueError("Array shapes must match.")

    errors = np.abs(actual - predicted)
    output_dir = create_output_directory(output_dir)

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(errors)

    ax.set_title("Absolute Error by Sample")
    ax.set_xlabel("Sample")
    ax.set_ylabel("Absolute Error")
    ax.grid(True)

    fig.tight_layout()
    fig.savefig(output_dir / "absolute_error.png")
    plt.close(fig)
