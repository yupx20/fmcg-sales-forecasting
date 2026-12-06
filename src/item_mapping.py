from pathlib import Path

import pandas as pd


BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
INPUT_FILE = DATA_DIR / "sales_data.parquet"

REQUIRED_COLUMNS = ["sku", "brand", "segment", "category"]
MATCHING_KEYS = ["sku", "brand", "segment"]


class UnionFind:
    """Disjoint-Set Union-Find with path compression and union by rank."""

    def __init__(self, size: int):
        self.parent = list(range(size))
        self.rank = [0] * size

    def find(self, x: int) -> int:
        if self.parent[x] != x:
            self.parent[x] = self.find(self.parent[x])
        return self.parent[x]

    def union(self, a: int, b: int):
        root_a = self.find(a)
        root_b = self.find(b)
        if root_a == root_b:
            return
        if self.rank[root_a] < self.rank[root_b]:
            root_a, root_b = root_b, root_a
        self.parent[root_b] = root_a
        if self.rank[root_a] == self.rank[root_b]:
            self.rank[root_a] += 1


def normalize_identifier(value) -> str | None:
    """Normalize string identifiers cleanly while filtering null-like tokens."""
    if pd.isna(value):
        return None
    cleaned = str(value).strip()
    if not cleaned or cleaned.lower() in {"nan", "none", "null"}:
        return None
    return cleaned


def main():
    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"Input file not found: {INPUT_FILE}. Run `python -m src.fetch_data` first."
        )

    df = pd.read_parquet(INPUT_FILE)
    missing_columns = [col for col in REQUIRED_COLUMNS if col not in df.columns]
    if missing_columns:
        raise ValueError(f"Missing required columns: {missing_columns}")

    print(f"Original records: {len(df):,}")

    # Extract unique (sku, brand, segment, category) combinations for efficient DSU
    meta = (
        df[REQUIRED_COLUMNS]
        .drop_duplicates()
        .sort_values(REQUIRED_COLUMNS)
        .reset_index(drop=True)
    )
    record_counts_by_sku = df.groupby("sku").size().to_dict()

    uf = UnionFind(len(meta))
    for col in MATCHING_KEYS:
        first_idx_by_val = {}
        for idx, raw_val in enumerate(meta[col]):
            ident = normalize_identifier(raw_val)
            if ident is None:
                continue
            if ident in first_idx_by_val:
                uf.union(idx, first_idx_by_val[ident])
            else:
                first_idx_by_val[ident] = idx

    components = {}
    for idx in range(len(meta)):
        root = uf.find(idx)
        components.setdefault(root, []).append(idx)

    component_info = []
    sku_to_item_id = {}
    for row_indices in components.values():
        comp_df = meta.iloc[row_indices]
        skus = sorted({
            normalize_identifier(x)
            for x in comp_df["sku"]
            if normalize_identifier(x) is not None
        })
        if not skus:
            raise ValueError("Connected component has no valid SKU.")

        item_id = f"ITEM-{skus[0]}"
        brands = sorted({
            normalize_identifier(x)
            for x in comp_df["brand"]
            if normalize_identifier(x) is not None
        })
        segments = sorted({
            normalize_identifier(x)
            for x in comp_df["segment"]
            if normalize_identifier(x) is not None
        })
        categories = sorted({
            normalize_identifier(x)
            for x in comp_df["category"]
            if normalize_identifier(x) is not None
        })
        rec_count = int(sum(record_counts_by_sku.get(s, 0) for s in skus))

        for s in skus:
            sku_to_item_id[s] = item_id

        component_info.append({
            "item_id": item_id,
            "category": "|".join(categories),
            "skus": skus,
            "brands": brands,
            "segments": segments,
            "record_count": rec_count,
        })

    item_ids = [c["item_id"] for c in component_info]
    if len(item_ids) != len(set(item_ids)):
        raise ValueError("Duplicate canonical item IDs detected.")

    df["item_id"] = df["sku"].map(sku_to_item_id)
    if df["item_id"].isna().any():
        raise ValueError("Unmapped SKUs remain in dataset.")

    mapping_df = pd.DataFrame([
        {
            "item_id": c["item_id"],
            "category": c["category"],
            "skus": "|".join(c["skus"]),
            "brands": "|".join(c["brands"]),
            "segments": "|".join(c["segments"]),
            "record_count": c["record_count"],
        }
        for c in component_info
    ]).sort_values("item_id").reset_index(drop=True)

    alias_rows = []
    for c in component_info:
        for val in c["skus"]:
            alias_rows.append({"alias_type": "SKU", "alias_value": val, "item_id": c["item_id"]})
        for val in c["brands"]:
            alias_rows.append({"alias_type": "Brand", "alias_value": val, "item_id": c["item_id"]})
        for val in c["segments"]:
            alias_rows.append({"alias_type": "Segment", "alias_value": val, "item_id": c["item_id"]})

    alias_df = pd.DataFrame(alias_rows)
    dup_check = alias_df.groupby(["alias_type", "alias_value"])["item_id"].nunique()
    if (dup_check > 1).any():
        raise ValueError("Ambiguous alias detected across multiple unified items.")

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    mapping_df.to_csv(DATA_DIR / "item_mapping.csv", index=False)
    alias_df.to_csv(DATA_DIR / "item_alias_lookup.csv", index=False)
    df.to_parquet(DATA_DIR / "sales_with_item_id.parquet", index=False)

    print("\n=== ITEM MAPPING SUMMARY (UNION-FIND) ===")
    print(f"Original records : {len(df):,}")
    print(f"Unified items    : {len(mapping_df)}")
    print(f"SKU aliases      : {(alias_df['alias_type'] == 'SKU').sum()}")
    print(f"Brand aliases    : {(alias_df['alias_type'] == 'Brand').sum()}")
    print(f"Segment aliases  : {(alias_df['alias_type'] == 'Segment').sum()}")
    print("\n=== UNIFIED ITEM CATALOG ===")
    print(mapping_df.to_string(index=False))
    print("\nSaved:")
    print(" - data/item_mapping.csv")
    print(" - data/item_alias_lookup.csv")
    print(" - data/sales_with_item_id.parquet")


if __name__ == "__main__":
    main()
