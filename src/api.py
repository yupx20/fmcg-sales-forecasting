from contextlib import asynccontextmanager
import json
import os
from pathlib import Path
import secrets
from typing import Literal

from dotenv import load_dotenv
from fastapi import Depends, FastAPI, HTTPException, Query, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.security import HTTPBasic, HTTPBasicCredentials
import pandas as pd
from pydantic import BaseModel, Field

load_dotenv()

# Environment-based credentials (defaults: admin / admin)
API_USERNAME = os.getenv("API_USERNAME", "admin")
API_PASSWORD = os.getenv("API_PASSWORD", "admin")

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
FORECAST_JSON_PATH = DATA_DIR / "forecast_results" / "forecast_10_months.json"
ITEM_MAPPING_PATH = DATA_DIR / "item_mapping.csv"
ALIAS_LOOKUP_PATH = DATA_DIR / "item_alias_lookup.csv"

# In-memory startup cache
CACHE = {
    "forecasts": {},
    "branches": [],
    "items": [],
    "item_mappings": {},
    "alias_map": {},
}


def load_cache():
    """Load precalculated forecasts, item mappings, and alias lookup into memory."""
    if FORECAST_JSON_PATH.exists():
        with open(FORECAST_JSON_PATH, encoding="utf-8") as f:
            forecasts = json.load(f)
        CACHE["forecasts"] = forecasts
        CACHE["branches"] = sorted({entry["branch"] for entry in forecasts.values()})
    else:
        CACHE["forecasts"] = {}
        CACHE["branches"] = []

    if ITEM_MAPPING_PATH.exists():
        m_df = pd.read_csv(ITEM_MAPPING_PATH)
        mappings = {}
        for _, row in m_df.iterrows():
            item_id = str(row["item_id"]).strip()
            skus = [s.strip() for s in str(row["skus"]).split("|") if s.strip()]
            brands = [b.strip() for b in str(row["brands"]).split("|") if b.strip()]
            segments = [sg.strip() for sg in str(row["segments"]).split("|") if sg.strip()]
            mappings[item_id] = {
                "item_id": item_id,
                "category": str(row.get("category", "")).strip(),
                "skus": skus,
                "brands": brands,
                "segments": segments,
                "record_count": int(row.get("record_count", 0)),
            }
        CACHE["item_mappings"] = mappings
        CACHE["items"] = sorted(list(mappings.keys()))

    if ALIAS_LOOKUP_PATH.exists():
        a_df = pd.read_csv(ALIAS_LOOKUP_PATH)
        alias_map = {}
        for _, row in a_df.iterrows():
            val = str(row["alias_value"]).strip().upper()
            target_id = str(row["item_id"]).strip()
            alias_map[val] = target_id
            if target_id.startswith("ITEM-"):
                alias_map[target_id.replace("ITEM-", "").upper()] = target_id
            alias_map[target_id.upper()] = target_id
        CACHE["alias_map"] = alias_map


@asynccontextmanager
async def lifespan(app: FastAPI):
    load_cache()
    yield


app = FastAPI(
    title="FMCG Multi-Branch Sales Forecasting API",
    description="REST API delivering 10-month revenue and unit quantity forecasts and unified item catalog.",
    version="2.0.0",
    lifespan=lifespan,
    docs_url="/docs",
    redoc_url="/redoc",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

security = HTTPBasic()


def verify_credentials(credentials: HTTPBasicCredentials = Depends(security)) -> str:
    """Validate HTTP Basic Auth against environment credentials."""
    correct_username = secrets.compare_digest(credentials.username, API_USERNAME)
    correct_password = secrets.compare_digest(credentials.password, API_PASSWORD)

    if not (correct_username and correct_password):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Incorrect username or password",
            headers={"WWW-Authenticate": "Basic"},
        )
    return credentials.username


class HealthResponse(BaseModel):
    status: str = "healthy"
    version: str = "2.0.0"
    forecasts_cached: int
    branches: list[str]


class BranchesResponse(BaseModel):
    branches: list[str]


class ItemInfo(BaseModel):
    item_id: str
    category: str
    skus: list[str]
    brands: list[str]
    segments: list[str]
    record_count: int


class ItemsResponse(BaseModel):
    count: int
    items: list[ItemInfo]


class ForecastPeriod(BaseModel):
    period: str = Field(..., examples=["2025-01"])
    value: int | float = Field(..., examples=[41250.85])
    lower: int | float = Field(..., examples=[36120.40])
    upper: int | float = Field(..., examples=[46381.30])


class ForecastResponse(BaseModel):
    branch: str = Field(..., examples=["PL-Central"])
    item_id: str = Field(..., examples=["ITEM-MI-006"])
    metric: str = Field(..., examples=["revenue"])
    model: str = Field(..., examples=["Holt"])
    forecast: list[ForecastPeriod]


def resolve_item_id(item_input: str) -> str | None:
    """Resolve a canonical item_id or alias (SKU, Brand, Segment) to canonical item_id."""
    if not CACHE["item_mappings"]:
        load_cache()

    cleaned = str(item_input).strip()
    if not cleaned:
        return None
    if cleaned in CACHE["item_mappings"]:
        return cleaned

    upper_val = cleaned.upper()
    if upper_val in CACHE["alias_map"]:
        return CACHE["alias_map"][upper_val]

    if not upper_val.startswith("ITEM-"):
        prefixed = f"ITEM-{upper_val}"
        if prefixed in CACHE["item_mappings"]:
            return prefixed
    return None


@app.get("/health", response_model=HealthResponse, tags=["System"])
def get_health():
    """Service status (no auth required)."""
    return {
        "status": "healthy",
        "version": "2.0.0",
        "forecasts_cached": len(CACHE["forecasts"]),
        "branches": CACHE["branches"],
    }


@app.get("/branches", response_model=BranchesResponse, tags=["Catalog"])
def get_branches(user: str = Depends(verify_credentials)):
    """List of available distribution branches (HTTP Basic Auth required)."""
    return {"branches": CACHE["branches"]}


@app.get("/items", response_model=ItemsResponse, tags=["Catalog"])
def get_items(
    search: str | None = Query(None, description="Optional search by item ID, category, SKU, brand, or segment"),
    user: str = Depends(verify_credentials),
):
    """List of unified items (after Union-Find SKU/Brand/Segment merging), with optional search."""
    items_list = list(CACHE["item_mappings"].values())
    if not search:
        return {"count": len(items_list), "items": items_list}

    q = search.strip().upper()
    resolved_id = resolve_item_id(search)

    filtered = []
    for item in items_list:
        if resolved_id and item["item_id"] == resolved_id:
            filtered.append(item)
            continue
        if (
            q in item["item_id"].upper()
            or q in item["category"].upper()
            or any(q in s.upper() for s in item["skus"])
            or any(q in b.upper() for b in item["brands"])
            or any(q in sg.upper() for sg in item["segments"])
        ):
            filtered.append(item)

    return {"count": len(filtered), "items": filtered}


@app.get("/items/{item_id}/mapping", response_model=ItemInfo, tags=["Catalog"])
def get_item_mapping(item_id: str, user: str = Depends(verify_credentials)):
    """All SKU, brand, and segment identifiers unified into that canonical item."""
    canonical_id = resolve_item_id(item_id)
    if not canonical_id or canonical_id not in CACHE["item_mappings"]:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Item '{item_id}' not found. Available items: {CACHE['items']}",
        )
    return CACHE["item_mappings"][canonical_id]


@app.get("/forecast", response_model=ForecastResponse, tags=["Forecasting"])
def get_forecast(
    branch: str = Query(..., description="Branch name (e.g. PL-Central, PL-North, PL-South)"),
    item_id: str = Query(..., description="Unified item ID or alias (e.g. ITEM-MI-006, MI-026, MiBrand4)"),
    metric: Literal["revenue", "quantity"] = Query(..., description="Metric: 'revenue' or 'quantity'"),
    user: str = Depends(verify_credentials),
):
    """Forecast for the next 10 months. Query params: branch, item_id, metric (revenue or quantity)."""
    matched_branch = None
    for b in CACHE["branches"]:
        if b.lower() == branch.strip().lower():
            matched_branch = b
            break

    if not matched_branch:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Unknown branch '{branch}'. Available branches: {CACHE['branches']}",
        )

    canonical_item_id = resolve_item_id(item_id)
    if not canonical_item_id or canonical_item_id not in CACHE["item_mappings"]:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Unknown item '{item_id}'. Available items: {CACHE['items']}",
        )

    cache_key = f"{matched_branch}|{canonical_item_id}|{metric.lower()}"
    cached_entry = CACHE["forecasts"].get(cache_key)

    if not cached_entry:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Forecast not found for branch '{matched_branch}', item '{canonical_item_id}', metric '{metric}'",
        )

    return {
        "branch": matched_branch,
        "item_id": canonical_item_id,
        "metric": metric.lower(),
        "model": cached_entry["model"],
        "forecast": cached_entry["forecast"],
    }
