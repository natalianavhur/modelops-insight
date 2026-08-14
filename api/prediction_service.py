from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
import json

import joblib
import pandas as pd

from database.queries import (
    get_model_version,
    get_model_state,
    get_model_artifact_path,
    get_model_dataset_version_id,
)

from database.registry import log_prediction_event

from services.explainability_service import (
    generate_local_explanation,
    generate_global_explanation,
)

FEATURES_PATH = Path("data/processed/features.csv")
ALLOWED_TICKERS = {"AAPL", "MSFT", "JPM", "BAC", "XOM", "CVX", "WMT", "AMZN", "JNJ", "PFE"}


class PredictionError(Exception):
    pass


class ModelNotFoundError(PredictionError):
    pass


class ModelNotActiveError(PredictionError):
    pass


class InvalidTickerError(PredictionError):
    pass


class ArtifactMissingError(PredictionError):
    pass


class FeatureRowNotFoundError(PredictionError):
    pass


@dataclass
class PredictionResult:
    ticker: str
    model_version_id: str
    prediction: int
    probability: float | None
    dataset_version_id: str
    feature_row_date: str
    timestamp: str


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def load_latest_feature_row(ticker: str, features_path: str | Path = FEATURES_PATH) -> pd.Series:
    if ticker not in ALLOWED_TICKERS:
        raise InvalidTickerError(f"Unsupported ticker: {ticker}")

    df = pd.read_csv(features_path)
    if "Date" not in df.columns or "ticker" not in df.columns:
        raise FeatureRowNotFoundError("features.csv is missing required columns.")

    df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
    df = df[df["ticker"] == ticker].sort_values("Date")

    if df.empty:
        raise FeatureRowNotFoundError(f"No feature rows found for ticker {ticker}")

    return df.iloc[-1]


def parse_feature_list(feature_list_raw: str | list[str]) -> list[str]:
    if isinstance(feature_list_raw, list):
        return feature_list_raw
    return json.loads(feature_list_raw)


def predict_for_ticker(
    ticker: str,
    model_version_id: str,
    db_path: str | Path | None = None,
    features_path: str | Path = FEATURES_PATH,
) -> PredictionResult:
    log_prediction_event(
        event_type="PREDICTION_REQUESTED",
        model_version_id=model_version_id,
        ticker=ticker,
        payload={},
        db_path=db_path,
    )

    model_row = get_model_version(model_version_id, db_path=db_path)
    if not model_row:
        log_prediction_event(
            event_type="PREDICTION_BLOCKED",
            model_version_id=model_version_id,
            ticker=ticker,
            payload={"reason": "unknown_model_version_id"},
            db_path=db_path,
        )
        raise ModelNotFoundError(f"Unknown model_version_id: {model_version_id}")

    state = model_row["state"]
    if state != "ACTIVE":
        log_prediction_event(
            event_type="PREDICTION_BLOCKED",
            model_version_id=model_version_id,
            ticker=ticker,
            payload={"reason": "model_not_active", "state": state},
            db_path=db_path,
        )
        raise ModelNotActiveError(f"Model {model_version_id} is not ACTIVE")

    artifact_path = Path(model_row["artifact_path"])
    if not artifact_path.exists():
        log_prediction_event(
            event_type="PREDICTION_BLOCKED",
            model_version_id=model_version_id,
            ticker=ticker,
            payload={"reason": "artifact_missing", "artifact_path": str(artifact_path)},
            db_path=db_path,
        )
        raise ArtifactMissingError(f"Artifact not found: {artifact_path}")

    feature_row = load_latest_feature_row(ticker, features_path=features_path)
    feature_columns = parse_feature_list(model_row["feature_list"])

    missing_cols = [col for col in feature_columns if col not in feature_row.index]
    if missing_cols:
        raise FeatureRowNotFoundError(f"Missing feature columns in features.csv: {missing_cols}")

    model = joblib.load(artifact_path)
    X = pd.DataFrame([feature_row[feature_columns].to_dict()])

    pred = int(model.predict(X)[0])

    probability = None
    if hasattr(model, "predict_proba"):
        probability = float(model.predict_proba(X)[0][1])

    result = PredictionResult(
        ticker=ticker,
        model_version_id=model_version_id,
        prediction=pred,
        probability=probability,
        dataset_version_id=model_row["dataset_version_id"],
        feature_row_date=str(pd.to_datetime(feature_row["Date"]).date()),
        timestamp=utc_now(),
    )

    log_prediction_event(
        event_type="PREDICTION_SUCCEEDED",
        model_version_id=model_version_id,
        ticker=ticker,
        payload={
            "prediction": pred,
            "probability": probability,
            "dataset_version_id": result.dataset_version_id,
            "feature_row_date": result.feature_row_date,
        },
        db_path=db_path,
    )

    return result

