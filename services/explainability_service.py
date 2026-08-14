from __future__ import annotations

from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any, List

import joblib
import numpy as np

from database.registry import log_prediction_event


@dataclass
class FeatureContribution:
    feature: str
    contribution: float


@dataclass
class GlobalFeatureImportance:
    feature: str
    importance: float


@dataclass
class LocalExplanationResult:
    model_version: str
    prediction: int
    probability: float
    explanations: List[FeatureContribution]
    top_positive: List[FeatureContribution]
    top_negative: List[FeatureContribution]


@dataclass
class GlobalExplanationResult:
    model_version: str
    method: str
    importances: List[GlobalFeatureImportance]
    top_features: List[GlobalFeatureImportance]


class ExplainabilityError(Exception):
    pass


def load_model(model_path: str | Path):
    try:
        return joblib.load(model_path)
    except Exception as e:
        raise ExplainabilityError(f"Failed to load model: {e}")


def _validate_feature_names_and_values(features: dict[str, Any]) -> tuple[list[str], np.ndarray]:
    if not features:
        raise ExplainabilityError("Features dictionary is empty.")

    filtered = {
        k: v
        for k, v in features.items()
        if k != "ticker"
    }

    if not filtered:
        raise ExplainabilityError("No numeric features available after filtering metadata fields.")

    feature_names = list(filtered.keys())

    try:
        values = np.array([float(filtered[k]) for k in feature_names], dtype=float)
    except Exception as e:
        raise ExplainabilityError(f"Feature values must be numeric: {e}")

    return feature_names, values


def compute_linear_feature_contributions(model, features: dict[str, Any]) -> list[FeatureContribution]:
    """
    Local explanation for linear models:
    contribution = feature_value * coefficient
    """
    if not hasattr(model, "coef_"):
        raise ExplainabilityError("Model does not support coefficient-based explanations.")

    feature_names, values = _validate_feature_names_and_values(features)

    coefs = model.coef_[0]
    if len(coefs) != len(feature_names):
        raise ExplainabilityError(
            f"Feature/coefficient mismatch: {len(feature_names)} features vs {len(coefs)} coefficients."
        )

    contributions = values * coefs

    return [
        FeatureContribution(feature=f, contribution=float(c))
        for f, c in zip(feature_names, contributions)
    ]


def compute_tree_global_importance(model, features: dict[str, Any]) -> list[GlobalFeatureImportance]:
    """
    Global explanation for tree-based models using feature_importances_.
    """
    if not hasattr(model, "feature_importances_"):
        raise ExplainabilityError("Model does not support tree-based global feature importance.")

    feature_names, _ = _validate_feature_names_and_values(features)
    importances = model.feature_importances_

    if len(importances) != len(feature_names):
        raise ExplainabilityError(
            f"Feature/importance mismatch: {len(feature_names)} features vs {len(importances)} importance values."
        )

    return [
        GlobalFeatureImportance(feature=f, importance=float(i))
        for f, i in zip(feature_names, importances)
    ]


def compute_linear_global_importance(model, features: dict[str, Any]) -> list[GlobalFeatureImportance]:
    """
    Global explanation for linear models using absolute coefficient magnitude.
    """
    if not hasattr(model, "coef_"):
        raise ExplainabilityError("Model does not support linear global importance.")

    feature_names, _ = _validate_feature_names_and_values(features)
    coefs = np.abs(model.coef_[0])

    if len(coefs) != len(feature_names):
        raise ExplainabilityError(
            f"Feature/coefficient mismatch: {len(feature_names)} features vs {len(coefs)} coefficients."
        )

    return [
        GlobalFeatureImportance(feature=f, importance=float(i))
        for f, i in zip(feature_names, coefs)
    ]


def summarize_local_contributions(
    explanations: list[FeatureContribution],
    top_k: int = 3,
) -> tuple[list[FeatureContribution], list[FeatureContribution]]:
    sorted_exp = sorted(explanations, key=lambda x: x.contribution, reverse=True)

    top_positive = sorted_exp[:top_k]
    top_negative = sorted(explanations, key=lambda x: x.contribution)[:top_k]

    return top_positive, top_negative


def summarize_global_importance(
    importances: list[GlobalFeatureImportance],
    top_k: int = 5,
) -> list[GlobalFeatureImportance]:
    return sorted(importances, key=lambda x: x.importance, reverse=True)[:top_k]


def generate_local_explanation(
    model_path: str | Path,
    model_version_id: str,
    features: dict[str, Any],
    prediction: int,
    probability: float,
    db_path: str | Path | None = None,
) -> dict:
    """
    Local explanation contract:
    {
        "model_version": str,
        "prediction": int,
        "probability": float,
        "explanations": [{"feature": str, "contribution": float}],
        "top_positive": [{"feature": str, "contribution": float}],
        "top_negative": [{"feature": str, "contribution": float}]
    }
    """
    model = load_model(model_path)

    explanations = compute_linear_feature_contributions(model, features)
    top_positive, top_negative = summarize_local_contributions(explanations)

    result = LocalExplanationResult(
        model_version=model_version_id,
        prediction=int(prediction),
        probability=float(probability),
        explanations=explanations,
        top_positive=top_positive,
        top_negative=top_negative,
    )

    payload = {
        "explanation_type": "local",
        "top_positive": [asdict(x) for x in top_positive],
        "top_negative": [asdict(x) for x in top_negative],
    }

    log_prediction_event(
        event_type="EXPLANATION_GENERATED",
        model_version_id=model_version_id,
        ticker=features.get("ticker", "UNKNOWN"),
        payload=payload,
        db_path=db_path,
    )

    return {
        "model_version": result.model_version,
        "prediction": result.prediction,
        "probability": result.probability,
        "explanations": [asdict(x) for x in result.explanations],
        "top_positive": [asdict(x) for x in result.top_positive],
        "top_negative": [asdict(x) for x in result.top_negative],
    }


def generate_global_explanation(
    model_path: str | Path,
    model_version_id: str,
    features: dict[str, Any],
    db_path: str | Path | None = None,
) -> dict:
    """
    Global explanation contract:
    {
        "model_version": str,
        "method": str,
        "importances": [{"feature": str, "importance": float}],
        "top_features": [{"feature": str, "importance": float}]
    }
    """
    model = load_model(model_path)

    if hasattr(model, "feature_importances_"):
        method = "tree_feature_importance"
        importances = compute_tree_global_importance(model, features)
    elif hasattr(model, "coef_"):
        method = "absolute_coefficients"
        importances = compute_linear_global_importance(model, features)
    else:
        raise ExplainabilityError(
            "Model does not support available global explanation methods."
        )

    top_features = summarize_global_importance(importances)

    result = GlobalExplanationResult(
        model_version=model_version_id,
        method=method,
        importances=importances,
        top_features=top_features,
    )

    log_prediction_event(
        event_type="GLOBAL_EXPLANATION_GENERATED",
        model_version_id=model_version_id,
        ticker=features.get("ticker", "UNKNOWN"),
        payload={
            "method": method,
            "top_features": [asdict(x) for x in top_features],
        },
        db_path=db_path,
    )

    return {
        "model_version": result.model_version,
        "method": result.method,
        "importances": [asdict(x) for x in result.importances],
        "top_features": [asdict(x) for x in result.top_features],
    }