from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from ingestion.ingest_data import load_stock, main


@pytest.fixture
def fake_yfinance_df() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "Date": pd.to_datetime(["2024-01-01", "2024-01-02"]),
            "Open": [100.0, 101.0],
            "High": [102.0, 103.0],
            "Low": [99.0, 100.0],
            "Close": [101.0, 102.0],
            "Volume": [1000, 1100],
        }
    )


def test_load_stock_returns_expected_columns(monkeypatch, fake_yfinance_df):
    monkeypatch.setattr(
        "ingestion.ingest_data.yf.download",
        lambda *args, **kwargs: fake_yfinance_df.set_index("Date"),
    )

    df = load_stock("AAPL", "Technology")

    assert list(df.columns) == ["Date", "Open", "High", "Low", "Close", "Volume", "ticker", "sector"]
    assert (df["ticker"] == "AAPL").all()
    assert (df["sector"] == "Technology").all()
    assert len(df) == 2


def test_load_stock_raises_if_required_columns_missing(monkeypatch):
    bad_df = pd.DataFrame(
        {
            "Date": pd.to_datetime(["2024-01-01"]),
            "Open": [100.0],
            "High": [102.0],
            "Low": [99.0],
            # Close missing
            "Volume": [1000],
        }
    )

    monkeypatch.setattr(
        "ingestion.ingest_data.yf.download",
        lambda *args, **kwargs: bad_df.set_index("Date"),
    )

    with pytest.raises(ValueError, match="Missing expected columns"):
        load_stock("AAPL", "Technology")


def test_main_writes_combined_dataset(monkeypatch, tmp_path):
    fake_df = pd.DataFrame(
        {
            "Date": pd.to_datetime(["2024-01-01", "2024-01-02"]),
            "Open": [100.0, 101.0],
            "High": [102.0, 103.0],
            "Low": [99.0, 100.0],
            "Close": [101.0, 102.0],
            "Volume": [1000, 1100],
        }
    )

    monkeypatch.setattr(
        "ingestion.ingest_data.yf.download",
        lambda *args, **kwargs: fake_df.set_index("Date"),
    )
    monkeypatch.setattr("ingestion.ingest_data.OUT_FILE", tmp_path / "stocks_combined.csv")

    main()

    out_file = tmp_path / "stocks_combined.csv"
    assert out_file.exists()

    combined = pd.read_csv(out_file)
    assert not combined.empty
    assert set(combined.columns) == {"Date", "Open", "High", "Low", "Close", "Volume", "ticker", "sector"}
    assert set(combined["ticker"].unique()) == {
        "AAPL", "MSFT", "JPM", "BAC", "XOM", "CVX", "WMT", "AMZN", "JNJ", "PFE"
    }