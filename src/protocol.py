from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import time
from typing import Any, Literal

import pandas as pd
from pydantic import BaseModel, Field

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from src.api import (
    API_USERNAME,
    API_PASSWORD,
    CACHE,
    load_cache,
    resolve_item_id,
)

DATA_DIR = BASE_DIR / "data"
AUDIT_LOG_PATH = DATA_DIR / "audit_log.jsonl"
RAW_SALES_PATH = DATA_DIR / "sales_data.parquet"

# Forecast older than 30 days is flagged as stale
FRESHNESS_THRESHOLD_DAYS = 30
DATA_SNAPSHOT_TIMESTAMP = "2024-12-31T23:59:59Z"


def log_audit_event(
    actor: str,
    tool_name: str,
    parameters: dict[str, Any],
    status: str,
    latency_ms: float,
    error_message: str | None = None,
):
    """Write read-only audit log entry to data/audit_log.jsonl. Never logs secrets."""
    AUDIT_LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    safe_params = {
        k: v for k, v in parameters.items()
        if "password" not in k.lower() and "token" not in k.lower()
    }
    entry = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "actor": actor,
        "tool": tool_name,
        "parameters": safe_params,
        "status": status,
        "latency_ms": round(latency_ms, 2),
        "error": error_message,
    }
    with open(AUDIT_LOG_PATH, "a", encoding="utf-8") as f:
        f.write(json.dumps(entry) + "\n")


# Tool Input Schemas (Strict Pydantic Validation)
class ListBranchesInput(BaseModel):
    pass


class SearchItemsInput(BaseModel):
    query: str = Field(..., min_length=1, description="Item ID, SKU, Brand, or Segment query (e.g. 'MI-026' or 'MiBrand4')")


class GetItemMappingInput(BaseModel):
    item_id: str = Field(..., min_length=1, description="Unified item ID or alias (e.g. 'ITEM-MI-006', 'MI-026', 'Milk-Seg2')")


class GetForecastInput(BaseModel):
    branch: str = Field(..., description="Branch name (e.g. 'PL-Central', 'PL-North', 'PL-South')")
    item_id: str = Field(..., description="Unified item ID or alias (e.g. 'ITEM-MI-006', 'MI-026')")
    metric: Literal["revenue", "quantity"] = Field(..., description="'revenue' (Currency) or 'quantity' (Units)")
    months: int = Field(10, ge=1, le=10, description="Forecast horizon in months (1 to 10)")


class GetSalesDataInput(BaseModel):
    branch: str | None = Field(None, description="Optional branch filter (region)")
    item_id: str | None = Field(None, description="Optional item filter or alias")
    limit: int = Field(20, ge=1, le=250, description="Maximum number of historical records to return")


def build_envelope(
    tool_name: str,
    data: Any,
    model_name: str = "data_store",
    forecast_generated_at: str | None = None,
) -> dict[str, Any]:
    """Wrap tool output into standardized enterprise envelope with audit and freshness metadata."""
    now = datetime.now(timezone.utc)
    gen_at = forecast_generated_at or now.isoformat()

    is_stale = False
    stale_warning = None
    try:
        dt_gen = datetime.fromisoformat(gen_at.replace("Z", "+00:00"))
        age_days = (now - dt_gen).days
        if age_days > FRESHNESS_THRESHOLD_DAYS:
            is_stale = True
            stale_warning = (
                f"STALE FORECAST ALERT: This forecast was generated on {gen_at} "
                f"({age_days} days ago). Threshold is {FRESHNESS_THRESHOLD_DAYS} days. "
                f"Please inform the business user that a forecast refresh is due."
            )
    except Exception:
        pass

    return {
        "source": "FMCG Enterprise Sales & Forecast Engine",
        "tool": tool_name,
        "generated_at": gen_at,
        "data_as_of": DATA_SNAPSHOT_TIMESTAMP,
        "model": model_name,
        "is_stale": is_stale,
        "stale_warning": stale_warning,
        "data": data,
    }


class LLMProtocol:
    def __init__(self, username: str = API_USERNAME, password: str = API_PASSWORD):
        if username != API_USERNAME or password != API_PASSWORD:
            raise PermissionError("401 Unauthorized: Invalid protocol credentials.")
        self.actor = username
        load_cache()

    def list_branches(self) -> dict[str, Any]:
        """Tool 1: Return list of available regional branches."""
        t0 = time.perf_counter()
        branches = CACHE["branches"]
        latency = (time.perf_counter() - t0) * 1000
        log_audit_event(self.actor, "list_branches", {}, "SUCCESS", latency)
        return build_envelope("list_branches", {"branches": branches})

    def search_items(self, query: str) -> dict[str, Any]:
        """Tool 2: Search unified items and resolve aliases (e.g. 'MI-026' -> 'ITEM-MI-006')."""
        t0 = time.perf_counter()
        q = query.strip()
        resolved_id = resolve_item_id(q)

        matches = []
        items_dict = CACHE["item_mappings"]

        if resolved_id and resolved_id in items_dict:
            matches.append({
                "resolved_from_query": q,
                "is_alias_match": resolved_id != q,
                **items_dict[resolved_id],
            })
        else:
            q_upper = q.upper()
            for item in items_dict.values():
                if (
                    q_upper in item["item_id"].upper()
                    or q_upper in item["category"].upper()
                    or any(q_upper in s.upper() for s in item["skus"])
                    or any(q_upper in b.upper() for b in item["brands"])
                    or any(q_upper in sg.upper() for sg in item["segments"])
                ):
                    matches.append(item)

        latency = (time.perf_counter() - t0) * 1000
        log_audit_event(self.actor, "search_items", {"query": query}, "SUCCESS", latency)
        return build_envelope("search_items", {
            "query": query,
            "match_count": len(matches),
            "items": matches,
        })

    def get_item_mapping(self, item_id: str) -> dict[str, Any]:
        """Tool 3: Get all merged SKU, brand, and segment identifiers for an item."""
        t0 = time.perf_counter()
        canonical_id = resolve_item_id(item_id)
        if not canonical_id or canonical_id not in CACHE["item_mappings"]:
            latency = (time.perf_counter() - t0) * 1000
            err = f"Item '{item_id}' not found. Available items: {CACHE['items']}"
            log_audit_event(self.actor, "get_item_mapping", {"item_id": item_id}, "ERROR", latency, err)
            return build_envelope("get_item_mapping", {"error": err, "found": False})

        mapping = CACHE["item_mappings"][canonical_id]
        latency = (time.perf_counter() - t0) * 1000
        log_audit_event(self.actor, "get_item_mapping", {"item_id": item_id}, "SUCCESS", latency)
        return build_envelope("get_item_mapping", {"found": True, "mapping": mapping})

    def get_forecast(self, branch: str, item_id: str, metric: str, months: int = 10) -> dict[str, Any]:
        """Tool 4: Get 10-month forecast (or specified months) with prediction intervals."""
        t0 = time.perf_counter()

        matched_branch = None
        for b in CACHE["branches"]:
            if b.lower() == branch.strip().lower():
                matched_branch = b
                break

        if not matched_branch:
            latency = (time.perf_counter() - t0) * 1000
            err = f"Branch '{branch}' not found. Available branches: {CACHE['branches']}"
            log_audit_event(self.actor, "get_forecast", {"branch": branch, "item_id": item_id, "metric": metric}, "ERROR", latency, err)
            return build_envelope("get_forecast", {"error": err, "found": False})

        canonical_id = resolve_item_id(item_id)
        if not canonical_id or canonical_id not in CACHE["item_mappings"]:
            latency = (time.perf_counter() - t0) * 1000
            err = f"Item '{item_id}' not found. Available items: {CACHE['items']}"
            log_audit_event(self.actor, "get_forecast", {"branch": branch, "item_id": item_id, "metric": metric}, "ERROR", latency, err)
            return build_envelope("get_forecast", {"error": err, "found": False})

        key = f"{matched_branch}|{canonical_id}|{metric.lower()}"
        entry = CACHE["forecasts"].get(key)
        if not entry:
            latency = (time.perf_counter() - t0) * 1000
            err = f"No forecast available for {key}"
            log_audit_event(self.actor, "get_forecast", {"key": key}, "ERROR", latency, err)
            return build_envelope("get_forecast", {"error": err, "found": False})

        horizon_slice = entry["forecast"][:months]
        latency = (time.perf_counter() - t0) * 1000
        log_audit_event(
            self.actor,
            "get_forecast",
            {"branch": branch, "item_id": item_id, "metric": metric, "months": months},
            "SUCCESS",
            latency,
        )

        return build_envelope(
            tool_name="get_forecast",
            data={
                "found": True,
                "branch": matched_branch,
                "item_id": canonical_id,
                "metric": metric.lower(),
                "requested_months": months,
                "forecast": horizon_slice,
            },
            model_name=entry.get("model", "Selected Best Model"),
        )

    def get_sales_data(self, branch: str | None = None, item_id: str | None = None, limit: int = 20) -> dict[str, Any]:
        """Tool 5: Get raw historical daily sales records (read-only)."""
        t0 = time.perf_counter()
        if not RAW_SALES_PATH.exists():
            latency = (time.perf_counter() - t0) * 1000
            err = "Raw sales data file not found."
            log_audit_event(self.actor, "get_sales_data", {}, "ERROR", latency, err)
            return build_envelope("get_sales_data", {"error": err, "found": False})

        df = pd.read_parquet(RAW_SALES_PATH)
        if branch:
            df = df[df["region"].str.lower() == branch.strip().lower()]
        if item_id:
            can_id = resolve_item_id(item_id)
            if can_id and can_id in CACHE["item_mappings"]:
                skus = CACHE["item_mappings"][can_id]["skus"]
                df = df[df["sku"].isin(skus)]
            else:
                df = df[df["sku"].str.upper() == item_id.strip().upper()]

        records = df.head(limit).to_dict(orient="records")
        latency = (time.perf_counter() - t0) * 1000
        log_audit_event(self.actor, "get_sales_data", {"branch": branch, "item_id": item_id, "limit": limit}, "SUCCESS", latency)
        return build_envelope("get_sales_data", {
            "total_matching_records": int(len(df)),
            "returned_count": len(records),
            "records": records,
        })


MCP_TOOL_DEFINITIONS = [
    {
        "name": "list_branches",
        "description": "Get all available regional distribution branches.",
        "parameters": {
            "type": "object",
            "properties": {},
        },
    },
    {
        "name": "search_items",
        "description": "Search unified items by SKU, Brand, or Segment. Automatically resolves aliases (e.g. 'MI-026' -> 'ITEM-MI-006').",
        "parameters": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Search term (e.g. 'MI-026', 'MiBrand4', 'Milk-Seg2')"}
            },
            "required": ["query"],
        },
    },
    {
        "name": "get_item_mapping",
        "description": "Get all merged SKUs, brands, and segments that map to a unified product family.",
        "parameters": {
            "type": "object",
            "properties": {
                "item_id": {"type": "string", "description": "Canonical item ID or alias (e.g. 'ITEM-MI-006', 'MI-026')"}
            },
            "required": ["item_id"],
        },
    },
    {
        "name": "get_forecast",
        "description": "Get precalculated 10-month revenue or unit quantity forecast with confidence intervals. Grounded data only.",
        "parameters": {
            "type": "object",
            "properties": {
                "branch": {"type": "string", "description": "Branch name (e.g. 'PL-Central', 'PL-North', 'PL-South')"},
                "item_id": {"type": "string", "description": "Item ID or alias (e.g. 'ITEM-MI-006', 'MI-026')"},
                "metric": {"type": "string", "enum": ["revenue", "quantity"], "description": "'revenue' or 'quantity'"},
                "months": {"type": "integer", "minimum": 1, "maximum": 10, "default": 10, "description": "Number of months ahead"},
            },
            "required": ["branch", "item_id", "metric"],
        },
    },
    {
        "name": "get_sales_data",
        "description": "Retrieve historical raw sales records from the FMCG sales store. Read-only.",
        "parameters": {
            "type": "object",
            "properties": {
                "branch": {"type": "string", "description": "Optional branch filter"},
                "item_id": {"type": "string", "description": "Optional item filter or alias"},
                "limit": {"type": "integer", "default": 20, "description": "Max rows to return"},
            },
        },
    },
]
