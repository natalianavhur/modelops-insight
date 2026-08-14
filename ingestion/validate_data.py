from __future__ import annotations
from database.registry import register_dataset_version, log_audit_event
import pandas as pd
from pathlib import Path
import json

PROJECT_ROOT = Path(__file__).resolve().parents[1]
INPUT_FILE = PROJECT_ROOT / "data" / "processed" / "stocks_combined.csv"
REPORT_FILE = PROJECT_ROOT / "data" / "processed" / "validation_report.json"

REQUIRED_COLUMNS = ["Date", "Open", "High", "Low", "Close", "Volume", "ticker", "sector"]


def validate(df: pd.DataFrame) -> dict:
    # Basic schema checks
    missing_cols = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing required columns: {missing_cols}")

    # Convert date to ensure it’s parseable
    df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
    bad_dates = int(df["Date"].isna().sum())

    report = {
        "rows": int(len(df)),
        "columns": list(df.columns),
        "missing_values": df.isnull().sum().to_dict(),
        "bad_date_rows": bad_dates,
        "tickers": sorted(df["ticker"].unique().tolist()),
        "sectors": sorted(df["sector"].unique().tolist()),
        "date_min": str(df["Date"].min().date()) if bad_dates == 0 else None,
        "date_max": str(df["Date"].max().date()) if bad_dates == 0 else None,
    }

    return report


if __name__ == "__main__":
    df = pd.read_csv(INPUT_FILE)
    report = validate(df)

    with open(REPORT_FILE, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    # Save report (keep what you already do, or add this)
    with open("data/processed/validation_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    # Register dataset version in SQLite (ModelOps traceability)
    tickers = sorted(df["ticker"].unique().tolist()) if "ticker" in df.columns else []
    sectors = sorted(df["sector"].unique().tolist()) if "sector" in df.columns else []

    # Ensure Date is treated as datetime for min/max
    df["Date"] = pd.to_datetime(df["Date"])
    date_min = df["Date"].min().date().isoformat()
    date_max = df["Date"].max().date().isoformat()

    dataset_version_id = register_dataset_version(
        source="Yahoo Finance (yfinance)",
        tickers=tickers,
        sectors=sectors,
        start_date="2015-01-01",
        end_date=date_max,
        row_count=len(df),
        date_min=date_min,
        date_max=date_max,
        file_path="data/processed/stocks_combined.csv",
        columns=list(df.columns),
    )

    log_audit_event(
        event_type="DATASET_VALIDATED",
        entity_type="dataset_version",
        entity_id=dataset_version_id,
        payload={"validation_report_path": "data/processed/validation_report.json"},
    )

    print("Registered dataset_version_id:", dataset_version_id)

    print(report)
    print(f"Saved validation report to: {REPORT_FILE}")