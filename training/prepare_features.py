import pandas as pd
from pathlib import Path
import json

PROJECT_ROOT = Path(__file__).resolve().parents[1]
INPUT_FILE = PROJECT_ROOT / "data" / "processed" / "stocks_combined.csv"
OUTPUT_FILE = PROJECT_ROOT / "data" / "processed" / "features.csv"
REPORT_FILE = PROJECT_ROOT / "data" / "processed" / "feature_report.json"


def prepare(df: pd.DataFrame) -> pd.DataFrame:
    # Ensure correct types
    df["Date"] = pd.to_datetime(df["Date"])

    # Sort for time-based features
    df = df.sort_values(["ticker", "Date"]).copy()

    # Cast numeric columns (safe guard)
    for col in ["Open", "High", "Low", "Close", "Volume"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    # Features
    df["return"] = df.groupby("ticker")["Close"].pct_change()
    df["ma_5"] = df.groupby("ticker")["Close"].rolling(5).mean().reset_index(0, drop=True)
    df["ma_10"] = df.groupby("ticker")["Close"].rolling(10).mean().reset_index(0, drop=True)
    df["vol_change"] = df.groupby("ticker")["Volume"].pct_change()

    # Target: next-day up/down
    df["target"] = (df.groupby("ticker")["Close"].shift(-1) > df["Close"]).astype(int)

    # Drop rows created by rolling/pct_change/shift
    df = df.dropna().reset_index(drop=True)

    return df


def make_report(df: pd.DataFrame) -> dict:
    return {
        "rows": int(len(df)),
        "columns": list(df.columns),
        "tickers": sorted(df["ticker"].unique().tolist()),
        "date_min": str(df["Date"].min().date()),
        "date_max": str(df["Date"].max().date()),
        "target_distribution": df["target"].value_counts().to_dict(),
    }


if __name__ == "__main__":
    df = pd.read_csv(INPUT_FILE)
    df = prepare(df)
    df.to_csv(OUTPUT_FILE, index=False)

    report = make_report(df)
    with open(REPORT_FILE, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print(f"Saved features to: {OUTPUT_FILE}")
    print(f"Saved feature report to: {REPORT_FILE}")
    print(report)