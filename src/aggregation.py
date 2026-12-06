from pathlib import Path

import pandas as pd


BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
INPUT_FILE = DATA_DIR / "sales_with_item_id.parquet"

REQUIRED_COLUMNS = [
    "date",
    "region",
    "item_id",
    "sku",
    "price_unit",
    "units_sold",
    "stock_available",
    "delivered_qty",
]

MIN_DAYS_FOR_COMPLETE_MONTH = 20


def main():
    print("Starting data cleaning and monthly aggregation...")

    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"{INPUT_FILE} not found. Run `python -m src.item_mapping` first."
        )

    df = pd.read_parquet(INPUT_FILE)
    missing_cols = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing required columns: {missing_cols}")

    print(f"Loaded {len(df):,} mapped sales records.")

    # 1. Parse dates and numeric types strictly
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    if df["date"].isna().any():
        raise ValueError("Invalid date entries detected.")

    df["month"] = df["date"].dt.to_period("M").dt.to_timestamp()
    df["branch"] = df["region"].astype(str).str.strip()
    df["units_sold"] = pd.to_numeric(df["units_sold"], errors="coerce")
    df["price_unit"] = pd.to_numeric(df["price_unit"], errors="coerce")
    df["delivered_qty"] = pd.to_numeric(df["delivered_qty"], errors="coerce")
    df["stock_available"] = pd.to_numeric(df["stock_available"], errors="coerce")

    if df[["units_sold", "price_unit", "delivered_qty", "stock_available"]].isna().any().any():
        raise ValueError("Non-numeric values detected in quantitative columns.")

    # 2. Audit and repair data quality issues
    issue_logs = []

    # 2a. Negative operational records (negative units_sold, delivered_qty, or stock_available)
    neg_mask = (df["units_sold"] < 0) | (df["delivered_qty"] < 0) | (df["stock_available"] < 0)
    for _, row in df.loc[neg_mask].iterrows():
        issue_logs.append({
            "issue_type": "negative_operational_record",
            "date": row["date"].strftime("%Y-%m-%d"),
            "branch": row["branch"],
            "sku": row["sku"],
            "item_id": row["item_id"],
            "raw_value": f"units={int(row['units_sold'])}, deliv={int(row['delivered_qty'])}, stock={int(row['stock_available'])}",
            "cleaned_value": "Excluded",
            "resolution": "Excluded corrupted record with negative sales/delivery/stock quantities",
        })
    if neg_mask.any():
        df = df.loc[~neg_mask].copy()

    # 2b. Partial opening/closing months (<20 observed calendar days)
    month_day_counts = df.groupby("month")["date"].nunique()
    partial_months = month_day_counts[month_day_counts < MIN_DAYS_FOR_COMPLETE_MONTH]
    for m_ts, day_cnt in partial_months.items():
        issue_logs.append({
            "issue_type": "partial_boundary_month",
            "date": m_ts.strftime("%Y-%m"),
            "branch": "ALL",
            "sku": "ALL",
            "item_id": "ALL",
            "raw_value": int(day_cnt),
            "cleaned_value": 0,
            "resolution": f"Excluded partial month ({int(day_cnt)} observed days < {MIN_DAYS_FOR_COMPLETE_MONTH})",
        })

    if not partial_months.empty:
        df = df[~df["month"].isin(partial_months.index)].copy()

    # 2c. Stockout-censored zero demand summary
    df["is_stockout_zero"] = (df["stock_available"] == 0) & (df["units_sold"] == 0)
    stockout_summary = (
        df[df["is_stockout_zero"]]
        .groupby([df["month"].dt.strftime("%Y-%m"), "branch", "item_id"], as_index=False)
        .agg(stockout_zero_records=("is_stockout_zero", "size"))
        .rename(columns={"month": "period"})
    )
    stockout_summary.to_csv(DATA_DIR / "stockout_audit_summary.csv", index=False)

    issues_df = pd.DataFrame(issue_logs)
    issues_df.to_csv(DATA_DIR / "data_quality_issues.csv", index=False)
    print(f"Logged {len(issues_df)} data quality events into data/data_quality_issues.csv")
    print(f"Audited {int(df['is_stockout_zero'].sum()):,} stockout zero-demand events into data/stockout_audit_summary.csv")

    # 3. Compute daily revenue and validate bounds
    df["revenue"] = df["units_sold"] * df["price_unit"]
    if (df["revenue"] < 0).any() or (df["units_sold"] < 0).any():
        raise ValueError("Negative revenue or units_sold values detected.")

    # 4. Monthly aggregation by (month, branch, item_id)
    monthly_df = (
        df.groupby(["month", "branch", "item_id"], as_index=False, sort=True)
        .agg(
            revenue=("revenue", "sum"),
            quantity=("units_sold", "sum"),
            stockout_events=("is_stockout_zero", "sum"),
            source_record_count=("item_id", "size"),
        )
        .sort_values(["month", "branch", "item_id"])
        .reset_index(drop=True)
    )
    print(f"Aggregated into {len(monthly_df):,} monthly series records.")

    # 5. Build continuous monthly timeline per (branch, item_id)
    continuous_records = []
    quality_rows = []

    for (branch, item_id), group in monthly_df.groupby(["branch", "item_id"]):
        group = group.sort_values("month").set_index("month")
        start_date = group.index.min()
        end_date = group.index.max()
        full_timeline = pd.date_range(start_date, end_date, freq="MS")

        observed_count = len(group)
        expected_count = len(full_timeline)
        missing_count = expected_count - observed_count
        missing_dates = full_timeline.difference(group.index)

        reindexed = group.reindex(full_timeline)
        interpolated_rev = reindexed["revenue"].interpolate(method="linear")
        interpolated_qty = reindexed["quantity"].interpolate(method="linear")

        for dt, row in reindexed.iterrows():
            is_interp = bool(pd.isna(row["revenue"]))
            continuous_records.append({
                "month": dt.strftime("%Y-%m-%d"),
                "branch": branch,
                "item_id": item_id,
                "revenue": round(float(interpolated_rev.loc[dt]), 2),
                "quantity": int(round(float(interpolated_qty.loc[dt]))),
                "is_interpolated": is_interp,
                "stockout_events": int(0 if pd.isna(row["stockout_events"]) else row["stockout_events"]),
                "source_record_count": int(0 if pd.isna(row["source_record_count"]) else row["source_record_count"]),
            })

        quality_rows.append({
            "branch": branch,
            "item_id": item_id,
            "first_month": start_date.strftime("%Y-%m-%d"),
            "last_month": end_date.strftime("%Y-%m-%d"),
            "observed_months": observed_count,
            "expected_months": expected_count,
            "missing_month_count": missing_count,
            "missing_months": "|".join(d.strftime("%Y-%m") for d in missing_dates),
            "revenue_ready_for_review": True,
            "quantity_ready_for_review": True,
        })

    clean_monthly_df = pd.DataFrame(continuous_records)
    readiness_df = pd.DataFrame(quality_rows)

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    clean_monthly_df.to_csv(DATA_DIR / "monthly_sales.csv", index=False)
    readiness_df.to_csv(DATA_DIR / "forecast_readiness.csv", index=False)

    print("\n=== AGGREGATION & READINESS SUMMARY ===")
    print(f"Total branch x item combinations : {len(readiness_df)}")
    print(f"Total forecast target series     : {len(readiness_df) * 2} (revenue + quantity)")
    print("Saved:")
    print(" - data/monthly_sales.csv")
    print(" - data/forecast_readiness.csv")
    print(" - data/data_quality_issues.csv")
    print(" - data/stockout_audit_summary.csv")


if __name__ == "__main__":
    main()
