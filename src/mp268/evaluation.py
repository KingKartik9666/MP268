"""Model evaluation utilities for the MP268 project."""

import numpy as np
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)


def validate_arrays(actual, predicted):
    """Validate actual and predicted arrays."""
    actual = np.asarray(actual)
    predicted = np.asarray(predicted)

    if actual.size == 0:
        raise ValueError("Actual values cannot be empty.")

    if predicted.size == 0:
        raise ValueError("Predicted values cannot be empty.")

    if actual.shape != predicted.shape:
        raise ValueError("Array shapes must match.")

    if not np.isfinite(actual).all():
        raise ValueError("Actual values contain invalid numbers.")

    if not np.isfinite(predicted).all():
        raise ValueError("Predictions contain invalid numbers.")

    return actual, predicted


def mean_absolute_error_metric(actual, predicted):
    """Calculate Mean Absolute Error."""
    actual, predicted = validate_arrays(actual, predicted)
    return float(mean_absolute_error(actual, predicted))


def mean_squared_error_metric(actual, predicted):
    """Calculate Mean Squared Error."""
    actual, predicted = validate_arrays(actual, predicted)
    return float(mean_squared_error(actual, predicted))


def root_mean_squared_error(actual, predicted):
    """Calculate Root Mean Squared Error."""
    actual, predicted = validate_arrays(actual, predicted)

    return float(
        np.sqrt(mean_squared_error(actual, predicted))
    )


def r_squared_metric(actual, predicted):
    """Calculate R-squared."""
    actual, predicted = validate_arrays(actual, predicted)

    if len(actual) < 2:
        raise ValueError("At least two observations are required.")

    return float(r2_score(actual, predicted))


def mean_absolute_percentage_error(actual, predicted):
    """Calculate MAPE excluding zero actual values."""
    actual, predicted = validate_arrays(actual, predicted)

    non_zero = actual != 0

    if not non_zero.any():
        raise ValueError("MAPE cannot be calculated for zero-only data.")

    return float(
        np.mean(
            np.abs(
                (actual[non_zero] - predicted[non_zero])
                / actual[non_zero]
            )
        ) * 100
    )


def calculate_all_metrics(actual, predicted):
    """Calculate the supported evaluation metrics."""
    actual, predicted = validate_arrays(actual, predicted)

    metrics = {
        "MAE": mean_absolute_error_metric(actual, predicted),
        "MSE": mean_squared_error_metric(actual, predicted),
        "RMSE": root_mean_squared_error(actual, predicted),
        "R2": r_squared_metric(actual, predicted),
    }

    if np.any(actual != 0):
        metrics["MAPE"] = mean_absolute_percentage_error(
            actual,
            predicted,
        )

    return metrics


def print_evaluation(metrics):
    """Print evaluation metrics."""
    print("\nMODEL EVALUATION")
    print("-" * 35)

    for name, value in metrics.items():
        print(f"{name}: {value:.4f}")


def compare_model_results(results):
    """Convert model results into a comparison dictionary."""
    if not results:
        raise ValueError("Results cannot be empty.")

    return {
        model_name: dict(metrics)
        for model_name, metrics in results.items()
    }


def best_model(results, metric="RMSE"):
    """Find the best model according to a metric."""
    if not results:
        raise ValueError("No models provided.")

    if metric not in next(iter(results.values())):
        raise KeyError(f"Metric '{metric}' is unavailable.")

    if metric == "R2":
        return max(
            results,
            key=lambda name: results[name][metric],
        )

    return min(
        results,
        key=lambda name: results[name][metric],
    )


def residuals(actual, predicted):
    """Return prediction residuals."""
    actual, predicted = validate_arrays(actual, predicted)
    return actual - predicted


def absolute_errors(actual, predicted):
    """Return absolute prediction errors."""
    actual, predicted = validate_arrays(actual, predicted)
    return np.abs(actual - predicted)


def error_statistics(actual, predicted):
    """Summarize the distribution of prediction errors."""
    errors = residuals(actual, predicted)

    return {
        "mean_error": float(np.mean(errors)),
        "median_error": float(np.median(errors)),
        "std_error": float(np.std(errors)),
        "maximum_error": float(np.max(np.abs(errors))),
        "minimum_error": float(np.min(errors)),
    }
