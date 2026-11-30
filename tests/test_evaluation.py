"""Tests for MP268 evaluation utilities."""

import pytest

from mp268.evaluation import (
    mean_absolute_error_metric,
    mean_squared_error_metric,
    root_mean_squared_error,
    r_squared_metric,
    mean_absolute_percentage_error,
    calculate_all_metrics,
    best_model,
    residuals,
    absolute_errors,
)


@pytest.fixture
def sample_data():
    actual = [100, 200, 300, 400]
    predicted = [110, 190, 290, 410]
    return actual, predicted


def test_mae(sample_data):
    actual, predicted = sample_data
    assert mean_absolute_error_metric(actual, predicted) == 10.0


def test_mse(sample_data):
    actual, predicted = sample_data
    assert mean_squared_error_metric(actual, predicted) == 100.0


def test_rmse(sample_data):
    actual, predicted = sample_data
    assert root_mean_squared_error(actual, predicted) == 10.0


def test_r2(sample_data):
    actual, predicted = sample_data
    assert isinstance(r_squared_metric(actual, predicted), float)


def test_mape(sample_data):
    actual, predicted = sample_data
    assert mean_absolute_percentage_error(actual, predicted) > 0


def test_calculate_all_metrics(sample_data):
    actual, predicted = sample_data
    metrics = calculate_all_metrics(actual, predicted)

    assert "MAE" in metrics
    assert "MSE" in metrics
    assert "RMSE" in metrics
    assert "R2" in metrics


def test_residuals(sample_data):
    actual, predicted = sample_data

    result = residuals(actual, predicted)

    assert list(result) == [-10, 10, 10, -10]


def test_absolute_errors(sample_data):
    actual, predicted = sample_data

    result = absolute_errors(actual, predicted)

    assert list(result) == [10, 10, 10, 10]


def test_invalid_empty_input():
    with pytest.raises(ValueError):
        mean_absolute_error_metric([], [])


def test_invalid_shape():
    with pytest.raises(ValueError):
        mean_absolute_error_metric([1, 2], [1])


def test_best_model():
    results = {
        "Model_A": {"RMSE": 20, "R2": 0.70},
        "Model_B": {"RMSE": 10, "R2": 0.90},
    }

    assert best_model(results, "RMSE") == "Model_B"


def test_best_model_r2():
    results = {
        "Model_A": {"RMSE": 20, "R2": 0.70},
        "Model_B": {"RMSE": 10, "R2": 0.90},
    }

    assert best_model(results, "R2") == "Model_B"
