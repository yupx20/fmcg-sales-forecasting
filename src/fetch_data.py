import json
from pathlib import Path

import kagglehub
import pandas as pd

KAGGLE_DATASET_SLUG = "beatafaron/fmcg-daily-sales-data-to-2022-2024"
SOURCE_CSV_NAME = "FMCG_2022_2024.csv"

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"


def fetch_and_export() -> pd.DataFrame:
    """Download public Kaggle FMCG dataset and export compressed Parquet + schema metadata."""
    print(f"Downloading public dataset '{KAGGLE_DATASET_SLUG}' via kagglehub...")
    dataset_path = Path(kagglehub.dataset_download(KAGGLE_DATASET_SLUG))
    csv_path = dataset_path / SOURCE_CSV_NAME

    if not csv_path.exists():
        raise FileNotFoundError(f"Expected {SOURCE_CSV_NAME} inside {dataset_path}")

    df = pd.read_csv(csv_path)
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    parquet_path = DATA_DIR / "sales_data.parquet"
    df.to_parquet(parquet_path, index=False)

    schema = []
    for col in df.columns:
        non_null = df[col].dropna()
        sample_vals = [str(v) for v in non_null.head(3).tolist()]
        schema.append({
            "name": col,
            "dtype": str(df[col].dtype),
            "non_null_count": int(non_null.shape[0]),
            "null_count": int(df[col].isna().sum()),
            "unique_count": int(df[col].nunique(dropna=True)),
            "sample_values": sample_vals,
        })

    schema_path = DATA_DIR / "field_schema.json"
    with open(schema_path, "w", encoding="utf-8") as f:
        json.dump(schema, f, indent=2, ensure_ascii=False)

    print(f"Dataset source : https://www.kaggle.com/datasets/{KAGGLE_DATASET_SLUG}")
    print(f"Rows loaded    : {len(df):,}")
    print(f"Columns        : {len(df.columns)}")
    print(f"Saved Parquet  : {parquet_path} ({parquet_path.stat().st_size / 1e6:.2f} MB)")
    print(f"Saved Schema   : {schema_path}")
    return df


if __name__ == "__main__":
    fetch_and_export()
