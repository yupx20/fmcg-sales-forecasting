import json
from pathlib import Path

import numpy as np
import pandas as pd


BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "data" / "sales_data.parquet"
SCHEMA_PATH = BASE_DIR / "data" / "field_schema.json"
REPORT_DIR = BASE_DIR / "reports"
REPORT_DIR.mkdir(exist_ok=True)


def main():
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"{DATA_PATH} not found. Run `python -m src.fetch_data` first."
        )

    df = pd.read_parquet(DATA_PATH)

    print("\n========== 1. DATASET OVERVIEW ==========")
    print(f"Rows    : {df.shape[0]:,}")
    print(f"Columns : {df.shape[1]}")
    print(f"Memory  : {df.memory_usage(deep=True).sum() / 1024:.2f} KB")

    print("\n========== 2. COLUMN NAMES ==========")
    for index, column in enumerate(df.columns, start=1):
        print(f"{index}. {column}")

    print("\n========== 3. FIRST FIVE ROWS ==========")
    print(df.head().to_string())

    print("\n========== 4. DATA TYPES ==========")
    print(df.dtypes.to_string())

    print("\n========== 5. MISSING VALUES ==========")
    missing = pd.DataFrame({
        "column": df.columns,
        "missing_count": df.isna().sum().values,
        "missing_percentage": (df.isna().mean().values * 100).round(2),
    }).sort_values("missing_percentage", ascending=False)
    print(missing.to_string(index=False))
    missing.to_csv(REPORT_DIR / "missing_values.csv", index=False)

    print("\n========== 6. UNIQUE VALUES ==========")
    unique_counts = pd.DataFrame({
        "column": df.columns,
        "unique_count": [df[col].nunique(dropna=True) for col in df.columns],
    })
    print(unique_counts.to_string(index=False))
    unique_counts.to_csv(REPORT_DIR / "unique_counts.csv", index=False)

    print("\n========== 7. DUPLICATE ROWS ==========")
    duplicate_count = int(df.duplicated().sum())
    print(f"Exact duplicate rows: {duplicate_count}")

    print("\n========== 8. NUMERIC SUMMARY ==========")
    numeric_df = df.select_dtypes(include=np.number)
    if not numeric_df.empty:
        summary = numeric_df.describe().T
        print(summary.to_string())
        summary.to_csv(REPORT_DIR / "numeric_summary.csv")

    print("\n========== 9. TEMPORAL & DATA QUALITY AUDIT ==========")
    df["date_parsed"] = pd.to_datetime(df["date"], errors="coerce")
    df["month"] = df["date_parsed"].dt.to_period("M")
    days_per_month = df.groupby("month")["date_parsed"].nunique()
    partial_months = days_per_month[days_per_month < 20]

    print(f"Date range             : {df['date_parsed'].min().date()} to {df['date_parsed'].max().date()}")
    print(f"Total distinct months  : {df['month'].nunique()}")
    print(f"Partial months (<20d)  : {partial_months.to_dict()}")
    print(f"Negative units_sold    : {(df['units_sold'] < 0).sum()}")
    print(f"Negative stock_avail   : {(df['stock_available'] < 0).sum()}")
    print(f"Negative delivered_qty : {(df['delivered_qty'] < 0).sum()}")
    print(f"Stockout zero-sales    : {((df['stock_available'] == 0) & (df['units_sold'] == 0)).sum():,}")

    if SCHEMA_PATH.exists():
        with open(SCHEMA_PATH, encoding="utf-8") as f:
            schema = json.load(f)
        print(f"Verified schema fields : {len(schema)}")

    print("\n========== 10. REPORTS SAVED ==========")
    print(f" - {REPORT_DIR / 'missing_values.csv'}")
    print(f" - {REPORT_DIR / 'unique_counts.csv'}")
    print(f" - {REPORT_DIR / 'numeric_summary.csv'}")
    print("\nEDA completed.")


if __name__ == "__main__":
    main()
