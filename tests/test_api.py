from fastapi.testclient import TestClient
import pytest

from src.api import app, load_cache

client = TestClient(app)


@pytest.fixture(autouse=True)
def init_cache():
    """Ensure in-memory cache is populated before tests run."""
    load_cache()


def test_health_no_auth():
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "healthy"
    assert data["forecasts_cached"] == 42
    assert "PL-Central" in data["branches"]
    assert "PL-North" in data["branches"]
    assert "PL-South" in data["branches"]


def test_valid_login():
    response = client.get("/branches", auth=("admin", "admin"))
    assert response.status_code == 200
    data = response.json()
    assert "branches" in data
    assert len(data["branches"]) == 3


def test_wrong_login():
    response = client.get("/branches", auth=("admin", "wrong_password"))
    assert response.status_code == 401
    assert "WWW-Authenticate" in response.headers


def test_missing_login():
    response = client.get("/branches")
    assert response.status_code == 401


def test_valid_forecast_revenue():
    response = client.get(
        "/forecast",
        params={"branch": "PL-Central", "item_id": "ITEM-MI-006", "metric": "revenue"},
        auth=("admin", "admin"),
    )
    assert response.status_code == 200
    data = response.json()
    assert data["branch"] == "PL-Central"
    assert data["item_id"] == "ITEM-MI-006"
    assert data["metric"] == "revenue"
    assert "model" in data
    assert len(data["forecast"]) == 10

    first_month = data["forecast"][0]
    assert "period" in first_month
    assert "value" in first_month
    assert "lower" in first_month
    assert "upper" in first_month
    assert first_month["value"] >= 0
    assert first_month["lower"] <= first_month["upper"]


def test_valid_forecast_with_alias():
    response = client.get(
        "/forecast",
        params={"branch": "PL-North", "item_id": "MI-026", "metric": "quantity"},
        auth=("admin", "admin"),
    )
    assert response.status_code == 200
    data = response.json()
    assert data["item_id"] == "ITEM-MI-006"
    assert data["metric"] == "quantity"
    assert len(data["forecast"]) == 10

    for p in data["forecast"]:
        assert isinstance(p["value"], int)
        assert isinstance(p["lower"], int)
        assert isinstance(p["upper"], int)


def test_unknown_branch():
    response = client.get(
        "/forecast",
        params={"branch": "UNKNOWN-REGION", "item_id": "ITEM-MI-006", "metric": "revenue"},
        auth=("admin", "admin"),
    )
    assert response.status_code == 404
    assert "Unknown branch" in response.json()["detail"]


def test_unknown_item():
    response = client.get(
        "/forecast",
        params={"branch": "PL-Central", "item_id": "NON_EXISTENT_SKU", "metric": "revenue"},
        auth=("admin", "admin"),
    )
    assert response.status_code == 404
    assert "Unknown item" in response.json()["detail"]


def test_invalid_metric():
    response = client.get(
        "/forecast",
        params={"branch": "PL-Central", "item_id": "ITEM-MI-006", "metric": "profit"},
        auth=("admin", "admin"),
    )
    assert response.status_code == 422


def test_items_search_and_alias():
    response = client.get("/items", params={"search": "MiBrand4"}, auth=("admin", "admin"))
    assert response.status_code == 200
    data = response.json()
    assert data["count"] >= 1
    assert data["items"][0]["item_id"] == "ITEM-MI-006"


def test_item_mapping():
    response = client.get("/items/ITEM-MI-006/mapping", auth=("admin", "admin"))
    assert response.status_code == 200
    data = response.json()
    assert data["item_id"] == "ITEM-MI-006"
    assert data["category"] == "Milk"
    assert "MI-026" in data["skus"]
    assert "MiBrand4" in data["brands"]
    assert "Milk-Seg2" in data["segments"]
