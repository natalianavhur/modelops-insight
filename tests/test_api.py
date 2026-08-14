from __future__ import annotations

from api.prediction_service import PredictionResult


def test_predict_endpoint_returns_200_for_active_model(client, monkeypatch):
    def fake_predict_for_ticker(ticker, model_version_id, db_path=None, features_path=None):
        return PredictionResult(
            ticker=ticker,
            model_version_id=model_version_id,
            prediction=1,
            probability=0.87,
            dataset_version_id="ds_001",
            feature_row_date="2024-01-11",
            timestamp="2026-03-13T00:00:00Z",
        )

    monkeypatch.setattr("api.main.predict_for_ticker", fake_predict_for_ticker)

    response = client.post(
        "/predict",
        json={"ticker": "AAPL", "model_version_id": "model_active_001"},
    )

    assert response.status_code == 200
    payload = response.json()
    assert payload["ticker"] == "AAPL"
    assert payload["model_version_id"] == "model_active_001"
    assert payload["dataset_version_id"] == "ds_001"
    assert payload["prediction"] == 1


def test_predict_endpoint_returns_403_for_non_active_model(client, monkeypatch):
    from api.prediction_service import ModelNotActiveError

    def fake_predict_for_ticker(ticker, model_version_id, db_path=None, features_path=None):
        raise ModelNotActiveError("Model is not ACTIVE")

    monkeypatch.setattr("api.main.predict_for_ticker", fake_predict_for_ticker)

    response = client.post(
        "/predict",
        json={"ticker": "AAPL", "model_version_id": "model_candidate_001"},
    )

    assert response.status_code == 403


def test_predict_endpoint_returns_404_for_missing_model(client, monkeypatch):
    from api.prediction_service import ModelNotFoundError

    def fake_predict_for_ticker(ticker, model_version_id, db_path=None, features_path=None):
        raise ModelNotFoundError("Unknown model_version_id")

    monkeypatch.setattr("api.main.predict_for_ticker", fake_predict_for_ticker)

    response = client.post(
        "/predict",
        json={"ticker": "AAPL", "model_version_id": "missing_model"},
    )

    assert response.status_code == 404


def test_predict_endpoint_returns_400_for_invalid_ticker(client, monkeypatch):
    from api.prediction_service import InvalidTickerError

    def fake_predict_for_ticker(ticker, model_version_id, db_path=None, features_path=None):
        raise InvalidTickerError("Unsupported ticker")

    monkeypatch.setattr("api.main.predict_for_ticker", fake_predict_for_ticker)

    response = client.post(
        "/predict",
        json={"ticker": "INVALID", "model_version_id": "model_active_001"},
    )

    assert response.status_code == 400


def test_predict_endpoint_validates_required_fields(client):
    response = client.post(
        "/predict",
        json={"ticker": "AAPL"},
    )

    assert response.status_code == 422