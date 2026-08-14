from __future__ import annotations
import yfinance as yf
import pandas as pd
from datetime import datetime
from pathlib import Path

STOCKS = {
    "AAPL": "Technology",
    "MSFT": "Technology",
    "JPM": "Finance",
    "BAC": "Finance",
    "XOM": "Energy",
    "CVX": "Energy",
    "WMT": "Consumer",
    "AMZN": "Consumer",
    "JNJ": "Healthcare",
    "PFE": "Healthcare",
}

START_DATE = "2015-01-01"
END_DATE = datetime.today().strftime("%Y-%m-%d")

PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = PROJECT_ROOT / "data" / "processed"
OUT_DIR.mkdir(parents=True, exist_ok=True)
OUT_FILE = OUT_DIR / "stocks_combined.csv"

DATASET_NAME = "yahoo_daily_core10"

"""

"""
def load_stock(ticker: str, sector: str) -> pd.DataFrame:
    df = yf.download(ticker, start=START_DATE, end=END_DATE, auto_adjust=False, progress=False)

    # If yfinance ever returns multi-index columns, flatten safely
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = [c[0] if isinstance(c, tuple) else c for c in df.columns]

    df = df.reset_index()

    # Keep only the columns we expect (prevents Close.1, High.1, etc.)
    expected_cols = ["Date", "Open", "High", "Low", "Close", "Volume"]
    missing = [c for c in expected_cols if c not in df.columns]
    if missing:
        raise ValueError(f"{ticker}: Missing expected columns: {missing}. Columns found: {list(df.columns)}")

    df = df[expected_cols].copy()
    df["ticker"] = ticker
    df["sector"] = sector

    return df

"""

"""

def main() -> None:
    all_data: list[pd.DataFrame] = []

    for ticker, sector in STOCKS.items():
        print(f"Loading {ticker}")
        all_data.append(load_stock(ticker, sector))

    combined = pd.concat(all_data, ignore_index=True)

    # Strong sanity checks
    if any(col.endswith(tuple(f".{i}" for i in range(1, 50))) for col in combined.columns):
        raise ValueError(f"Unexpected duplicate-suffixed columns found: {combined.columns.tolist()}")

    required = {"Date", "Open", "High", "Low", "Close", "Volume", "ticker", "sector"}
    if set(combined.columns) != required:
        raise ValueError(f"Schema mismatch. Found: {combined.columns.tolist()}")

    combined.to_csv(OUT_FILE, index=False)
    print(f"Dataset saved to {OUT_FILE}")


if __name__ == "__main__":
    main()
