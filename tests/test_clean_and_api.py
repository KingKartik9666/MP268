import json
import logging
from unittest.mock import patch
import joblib
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sklearn.dummy import DummyRegressor

dummy_model = DummyRegressor(strategy="constant", constant=18500.0)
dummy_model.fit([[0]], [18500.0])

with patch.object(joblib, "load", return_value=dummy_model):
    import app.main as app_main

import src.mp268.checks as checks
from src.mp268.clean import clean_dataframe


@pytest.fixture(autouse=True)
def mock_champion_model(monkeypatch):
    monkeypatch.setattr(app_main, "model", dummy_model)


client = TestClient(app_main.app)


def test_root_endpoint():
    response = client.get("/")
    assert response.status_code == 200
    body = response.json()
    assert body["service"] == "MP268 Surat Fuel Sales Prediction Service"
    assert body["status"] == "running"
    assert body["model_loaded"] is True


def test_health_endpoint():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}



def test_predict_valid_and_json_logging(capsys):
    payload = {
        "highway_distance_km": 5.2,
        "nearby_pumps": 4,
        "price_rs": 98.5,
        "trucks_passing": 1200,
        "temp_c": 31.0,
        "staff": 8.0,
        "ownership": "private",
        "zone": "Highway",
    }

    response = client.post("/predict", json=payload)

    assert response.status_code == 200
    assert response.json()["prediction"] == pytest.approx(18500.0)

    captured = capsys.readouterr()
    log_lines = [
        line for line in captured.out.splitlines()
        if line.strip()
    ]

    assert len(log_lines) >= 1

    parsed = json.loads(log_lines[-1])
    assert parsed["logger"] == "mp268.api"
    assert parsed["message"] == "prediction_completed"
    assert parsed["zone"] == "Highway"
    assert parsed["ownership"] == "private"



def test_predict_exact_boundary_values_allowed():
    payload = {
        "highway_distance_km": 5.2,
        "nearby_pumps": 4,
        "price_rs": 98.5,
        "trucks_passing": 4000,
        "temp_c": 31.0,
        "staff": 1.5,
        "ownership": "cooperative",
        "zone": "City",
    }
    response = client.post("/predict", json=payload)
    assert response.status_code == 200


def test_predict_rejects_trucks_above_4000():
    payload = {
        "highway_distance_km": 5.2,
        "nearby_pumps": 4,
        "price_rs": 98.5,
        "trucks_passing": 4001,
        "temp_c": 31.0,
        "staff": 8.0,
        "ownership": "private",
        "zone": "Highway",
    }
    response = client.post("/predict", json=payload)
    assert response.status_code == 422


def test_predict_rejects_staff_below_1_5():
    payload = {
        "highway_distance_km": 5.2,
        "nearby_pumps": 4,
        "price_rs": 98.5,
        "trucks_passing": 1200,
        "temp_c": 31.0,
        "staff": 1.4,
        "ownership": "private",
        "zone": "Highway",
    }
    response = client.post("/predict", json=payload)
    assert response.status_code == 422


def test_predict_rejects_invalid_category():
    payload = {
        "highway_distance_km": 5.2,
        "nearby_pumps": 4,
        "price_rs": 98.5,
        "trucks_passing": 1200,
        "temp_c": 31.0,
        "staff": 5.0,
        "ownership": "unknown_owner",
        "zone": "Highway",
    }
    response = client.post("/predict", json=payload)
    assert response.status_code == 422


def test_predict_rejects_invalid_zone():
    payload = {
        "highway_distance_km": 5.2,
        "nearby_pumps": 4,
        "price_rs": 98.5,
        "trucks_passing": 1200,
        "temp_c": 31.0,
        "staff": 5.0,
        "ownership": "public_sector",
        "zone": "Rural",
    }
    response = client.post("/predict", json=payload)
    assert response.status_code == 422


def test_clean_dataframe_raises_on_missing_required_column():
    cfg = checks.load_params()
    incomplete_df = pd.DataFrame([{"highway_distance_km": 5.0, "zone": "Highway"}])
    with pytest.raises(ValueError, match="Missing required columns"):
        clean_dataframe(incomplete_df, cfg, is_train=False)


def test_clean_dataframe_inference_mode_preserves_rows():
    cfg = checks.load_params()
    row = {
        "highway_distance_km": 15.0,
        "nearby_pumps": 3,
        "price_rs": 95.0,
        "trucks_passing": 900,
        "temp_c": 25.0,
        "staff": 9999,
        "ownership": "PUB.",
        "zone": "Industrial",
    }
    inference_df = pd.DataFrame([row, row])
    cleaned = clean_dataframe(inference_df, cfg, is_train=False)
    assert len(cleaned) == 2
    assert cleaned.loc[0, "highway_distance_km"] == pytest.approx(15.0)
    assert pd.isna(cleaned.loc[0, "staff"])
    assert list(cleaned["ownership"]) == ["public_sector", "public_sector"]


def test_all_checks_and_clean_dataframe():
    cfg = checks.load_params()
    row_a = {
        "record_id": "R1",
        "date": "2026-01-01",
        "highway_distance_km": 5.0,
        "nearby_pumps": 3,
        "price_rs": 95.0,
        "trucks_passing": 900,
        "temp_c": 25.0,
        "staff": 9999,
        "ownership": "PUB.",
        "zone": "Highway",
        "litres_from_tank_dip_next_day": 15010,
        "litres_per_day": 15000,
    }
    row_b = {
        "record_id": "R2",
        "date": "2026-01-02",
        "highway_distance_km": 6000.0,
        "nearby_pumps": 4,
        "price_rs": 96.0,
        "trucks_passing": 1100,
        "temp_c": 26.0,
        "staff": 10,
        "ownership": " cooperative ",
        "zone": "Industrial",
        "litres_from_tank_dip_next_day": 21020,
        "litres_per_day": 21000,
    }
    row_c = {
        "record_id": "R3",
        "date": "2026-01-03",
        "highway_distance_km": 4.0,
        "nearby_pumps": 2,
        "price_rs": 94.0,
        "trucks_passing": 800,
        "temp_c": 24.0,
        "staff": 6,
        "ownership": "private",
        "zone": "City",
        "litres_from_tank_dip_next_day": 12010,
        "litres_per_day": 12000,
    }
    row_d = {
        "record_id": "R4",
        "date": "2026-01-04",
        "highway_distance_km": 4.5,
        "nearby_pumps": 3,
        "price_rs": 95.5,
        "trucks_passing": 850,
        "temp_c": 24.5,
        "staff": 7,
        "ownership": "public sector",
        "zone": "City",
        "litres_from_tank_dip_next_day": 13510,
        "litres_per_day": 13500,
    }
    synthetic_train = pd.DataFrame([row_a, row_b, row_c, row_d, row_a])
    synthetic_later = synthetic_train.drop(columns=["litres_from_tank_dip_next_day"]).assign(
        ownership=["public_sector", "cooperative", "private", "public_sector", "public_sector"]
    )
    synthetic_holdout = synthetic_later.drop(columns=["litres_per_day"])

    assert checks.check_unit_mixup(synthetic_train, ["highway_distance_km"])["details"]["factor"] == 1000
    assert checks.check_stuck_sensor(synthetic_train, ["highway_distance_km"])["present"] is False
    assert checks.check_leaking_column(synthetic_train, synthetic_holdout, "litres_per_day")["present"] is True
    assert checks.check_duplicate_rows(synthetic_train)["count"] == 1
    assert checks.check_sentinel_value(synthetic_train, ["staff"])["present"] is True
    assert checks.check_target_typos(synthetic_train, "litres_per_day")["present"] is False
    assert checks.check_spelling_variants(synthetic_train, synthetic_later, ["ownership"])["present"] is True

    cleaned = clean_dataframe(synthetic_train, cfg, is_train=True)
    assert len(cleaned) == 4
    assert "litres_from_tank_dip_next_day" not in cleaned.columns
    assert cleaned.loc[1, "highway_distance_km"] == pytest.approx(6.0)
    assert pd.isna(cleaned.loc[0, "staff"])
    assert list(cleaned["ownership"]) == ["public_sector", "cooperative", "private", "public_sector"]
