from __future__ import annotations

import pandas as pd
import pytest

from ingestion.validate_data import validate


@pytest.fixture
def valid_stock_df() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "Date": ["2024-01-01", "2024-01-02"],
            "Open": [100.0, 101.0],
            "High": [102.0, 103.0],
            "Low": [99.0, 100.0],
            "Close": [101.0, 102.0],
            "Volume": [1000, 1100],
            "ticker": ["AAPL", "AAPL"],
            "sector": ["Technology", "Technology"],
        }
    )


def test_validate_returns_expected_report(valid_stock_df):
    report = validate(valid_stock_df.copy())

    assert report["rows"] == 2
    assert "missing_values" in report
    assert "columns" in report
    assert "tickers" in report
    assert "sectors" in report
    assert "date_min" in report
    assert "date_max" in report

    assert report["tickers"] == ["AAPL"]
    assert report["sectors"] == ["Technology"]
    assert report["bad_date_rows"] == 0
    assert report["date_min"] == "2024-01-01"
    assert report["date_max"] == "2024-01-02"


def test_validate_raises_if_required_columns_missing(valid_stock_df):
    df = valid_stock_df.drop(columns=["Volume"])

    with pytest.raises(ValueError, match="Missing required columns"):
        validate(df)


def test_validate_counts_bad_dates(valid_stock_df):
    df = valid_stock_df.copy()
    df.loc[1, "Date"] = "not-a-date"

    report = validate(df)

    assert report["bad_date_rows"] == 1
    assert report["date_min"] is None
    assert report["date_max"] is None