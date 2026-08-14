from __future__ import annotations

import sqlite3

import joblib
import numpy as np
import pytest
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression

from services.explainability_service import (
    ExplainabilityError,
    generate_global_explanation,
    generate_local_explanation,
)


def test_generate_local_explanation_returns_expected_structure(tmp_path):
    X = np.array(
        [
            [0.1, 0.2, 1000],
            [0.2, 0.3, 1100],
            [0.3, 0.4, 1200],
            [0.4, 0.5, 1300],
        ]
    )
    y = np.array([0, 0, 1, 1])

    model = LogisticRegression(max_iter=1000)
    model.fit(X, y)

    model_path = tmp_path / "logreg_model.pkl"
    joblib.dump(model, model_path)

    features = {
        "return": 0.25,
        "ma_5": 0.35,
        "Volume": 1150,
        "ticker": "AAPL",
    }

    result = generate_local_explanation(
        model_path=model_path,
        model_version_id="model_local_001",
        features=features,
        prediction=1,
        probability=0.82,
    )

    assert result["model_version"] == "model_local_001"
    assert result["prediction"] == 1
    assert result["probability"] == 0.82

    assert "explanations" in result
    assert "top_positive" in result
    assert "top_negative" in result

    assert isinstance(result["explanations"], list)
    assert len(result["explanations"]) == 3

    feature_names = [item["feature"] for item in result["explanations"]]
    assert "return" in feature_names
    assert "ma_5" in feature_names
    assert "Volume" in feature_names


def test_generate_local_explanation_logs_audit_event(tmp_path, seeded_db, patch_test_db):
    X = np.array(
        [
            [0.1, 0.2, 1000],
            [0.2, 0.3, 1100],
            [0.3, 0.4, 1200],
            [0.4, 0.5, 1300],
        ]
    )
    y = np.array([0, 0, 1, 1])

    model = LogisticRegression(max_iter=1000)
    model.fit(X, y)

    model_path = tmp_path / "logreg_model.pkl"
    joblib.dump(model, model_path)

    features = {
        "return": 0.25,
        "ma_5": 0.35,
        "Volume": 1150,
        "ticker": "AAPL",
    }

    generate_local_explanation(
        model_path=model_path,
        model_version_id=seeded_db["active_model_id"],
        features=features,
        prediction=1,
        probability=0.82,
        db_path=seeded_db["db_path"],
    )

    conn = sqlite3.connect(seeded_db["db_path"])
    row = conn.execute(
        """
        SELECT event_type, entity_id, payload_json
        FROM audit_events
        WHERE entity_id = ?
        ORDER BY created_at DESC
        LIMIT 1
        """,
        (seeded_db["active_model_id"],),
    ).fetchone()
    conn.close()

    assert row is not None
    assert row[0] == "EXPLANATION_GENERATED"
    assert row[1] == seeded_db["active_model_id"]


def test_generate_global_explanation_for_linear_model(tmp_path):
    X = np.array(
        [
            [0.1, 0.2, 1000],
            [0.2, 0.3, 1100],
            [0.3, 0.4, 1200],
            [0.4, 0.5, 1300],
        ]
    )
    y = np.array([0, 0, 1, 1])

    model = LogisticRegression(max_iter=1000)
    model.fit(X, y)

    model_path = tmp_path / "logreg_model.pkl"
    joblib.dump(model, model_path)

    features = {
        "return": 0.25,
        "ma_5": 0.35,
        "Volume": 1150,
        "ticker": "AAPL",
    }

    result = generate_global_explanation(
        model_path=model_path,
        model_version_id="model_global_linear_001",
        features=features,
    )

    assert result["model_version"] == "model_global_linear_001"
    assert result["method"] == "absolute_coefficients"
    assert "importances" in result
    assert "top_features" in result

    assert isinstance(result["importances"], list)
    assert len(result["importances"]) == 3

    feature_names = [item["feature"] for item in result["importances"]]
    assert "return" in feature_names
    assert "ma_5" in feature_names
    assert "Volume" in feature_names


def test_generate_global_explanation_for_tree_model(tmp_path):
    X = np.array(
        [
            [0.1, 0.2, 1000],
            [0.2, 0.3, 1100],
            [0.3, 0.4, 1200],
            [0.4, 0.5, 1300],
            [0.5, 0.6, 1400],
            [0.6, 0.7, 1500],
        ]
    )
    y = np.array([0, 0, 1, 1, 1, 0])

    model = RandomForestClassifier(n_estimators=10, random_state=42)
    model.fit(X, y)

    model_path = tmp_path / "rf_model.pkl"
    joblib.dump(model, model_path)

    features = {
        "return": 0.25,
        "ma_5": 0.35,
        "Volume": 1150,
        "ticker": "AAPL",
    }

    result = generate_global_explanation(
        model_path=model_path,
        model_version_id="model_global_tree_001",
        features=features,
    )

    assert result["model_version"] == "model_global_tree_001"
    assert result["method"] == "tree_feature_importance"
    assert "importances" in result
    assert "top_features" in result

    assert isinstance(result["importances"], list)
    assert len(result["importances"]) == 3


def test_generate_global_explanation_logs_audit_event(tmp_path, seeded_db, patch_test_db):
    X = np.array(
        [
            [0.1, 0.2, 1000],
            [0.2, 0.3, 1100],
            [0.3, 0.4, 1200],
            [0.4, 0.5, 1300],
            [0.5, 0.6, 1400],
            [0.6, 0.7, 1500],
        ]
    )
    y = np.array([0, 0, 1, 1, 1, 0])

    model = RandomForestClassifier(n_estimators=10, random_state=42)
    model.fit(X, y)

    model_path = tmp_path / "rf_model.pkl"
    joblib.dump(model, model_path)

    features = {
        "return": 0.25,
        "ma_5": 0.35,
        "Volume": 1150,
        "ticker": "AAPL",
    }

    generate_global_explanation(
        model_path=model_path,
        model_version_id=seeded_db["active_model_id"],
        features=features,
        db_path=seeded_db["db_path"],
    )

    conn = sqlite3.connect(seeded_db["db_path"])
    row = conn.execute(
        """
        SELECT event_type, entity_id
        FROM audit_events
        WHERE entity_id = ?
        ORDER BY created_at DESC
        LIMIT 1
        """,
        (seeded_db["active_model_id"],),
    ).fetchone()
    conn.close()

    assert row is not None
    assert row[0] == "GLOBAL_EXPLANATION_GENERATED"
    assert row[1] == seeded_db["active_model_id"]


def test_generate_local_explanation_fails_for_invalid_model(tmp_path):
    bad_path = tmp_path / "bad_model.pkl"
    bad_path.write_text("not a model", encoding="utf-8")

    with pytest.raises(ExplainabilityError):
        generate_local_explanation(
            model_path=bad_path,
            model_version_id="bad_model_001",
            features={"return": 0.1, "ticker": "AAPL"},
            prediction=0,
            probability=0.5,
        )


def test_generate_local_explanation_fails_for_empty_features(tmp_path):
    X = np.array([[0.1], [0.2], [0.3], [0.4]])
    y = np.array([0, 0, 1, 1])

    model = LogisticRegression(max_iter=1000)
    model.fit(X, y)

    model_path = tmp_path / "logreg_model.pkl"
    joblib.dump(model, model_path)

    with pytest.raises(ExplainabilityError):
        generate_local_explanation(
            model_path=model_path,
            model_version_id="empty_features_model",
            features={},
            prediction=1,
            probability=0.7,
        )