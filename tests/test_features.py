from __future__ import annotations

import pandas as pd

from training.prepare_features import prepare, make_report


def make_input_df() -> pd.DataFrame:
    rows = []
    for i in range(15):
        rows.append(
            {
                "Date": f"2024-01-{i+1:02d}",
                "Open": 100 + i,
                "High": 101 + i,
                "Low": 99 + i,
                "Close": 100 + i,
                "Volume": 1000 + 10 * i,
                "ticker": "AAPL",
                "sector": "Technology",
            }
        )
    return pd.DataFrame(rows)


def test_prepare_creates_expected_feature_columns():
    df = make_input_df()
    featured = prepare(df)

    expected_cols = {
        "Date",
        "Open",
        "High",
        "Low",
        "Close",
        "Volume",
        "ticker",
        "sector",
        "return",
        "ma_5",
        "ma_10",
        "vol_change",
        "target",
    }

    assert expected_cols.issubset(set(featured.columns))
    assert not featured.empty


def test_prepare_outputs_binary_target():
    df = make_input_df()
    featured = prepare(df)

    assert "target" in featured.columns
    assert set(featured["target"].unique()).issubset({0, 1})


def test_make_report_returns_expected_fields():
    df = make_input_df()
    featured = prepare(df)
    report = make_report(featured)

    assert report["rows"] == len(featured)
    assert "columns" in report
    assert "tickers" in report
    assert "date_min" in report
    assert "date_max" in report
    assert "target_distribution" in report

    assert report["tickers"] == ["AAPL"]