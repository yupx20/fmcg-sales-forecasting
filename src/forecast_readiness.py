from pathlib import Path

import pandas as pd


BASE_DIR = Path(__file__).resolve().parent.parent
INPUT_FILE = BASE_DIR / "data" / "monthly_sales.csv"
OUTPUT_FILE = BASE_DIR / "data" / "forecast_readiness.csv"


def main():
    df = pd.read_csv(INPUT_FILE)
    df["month"] = pd.to_datetime(df["month"])

    results = []
    for (branch, item_id), group in df.groupby(["branch", "item_id"]):
        group = group.sort_values("month")
        expected_months = pd.date_range(start=group["month"].min(), end=group["month"].max(), freq="MS")
        observed_months = pd.DatetimeIndex(group["month"].drop_duplicates())
        missing_months = expected_months.difference(observed_months)

        expected_count = len(expected_months)
        observed_count = len(observed_months)
        rev_valid = int(group["revenue"].notna().sum())
        qty_valid = int(group["quantity"].notna().sum())

        results.append({
            "branch": branch,
            "item_id": item_id,
            "first_month": group["month"].min().strftime("%Y-%m-%d"),
            "last_month": group["month"].max().strftime("%Y-%m-%d"),
            "observed_months": observed_count,
            "expected_months": expected_count,
            "missing_month_count": len(missing_months),
            "missing_months": "|".join(x.strftime("%Y-%m") for x in missing_months),
            "revenue_valid_months": rev_valid,
            "quantity_valid_months": qty_valid,
            "revenue_ready_for_review": len(missing_months) == 0 and rev_valid == expected_count,
            "quantity_ready_for_review": len(missing_months) == 0 and qty_valid == expected_count,
        })

    readiness_df = pd.DataFrame(results)
    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    readiness_df.to_csv(OUTPUT_FILE, index=False)

    print("\n=== FORECAST READINESS ===")
    print(readiness_df.to_string(index=False))
    print(f"\nSaved: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
