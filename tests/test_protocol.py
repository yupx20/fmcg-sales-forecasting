import json
import pytest

from src.protocol import AUDIT_LOG_PATH, LLMProtocol


@pytest.fixture
def protocol():
    return LLMProtocol(username="admin", password="admin")


def test_auth_failure():
    with pytest.raises(PermissionError):
        LLMProtocol(username="admin", password="wrong_password")


def test_list_branches(protocol):
    res = protocol.list_branches()
    assert res["source"] == "FMCG Enterprise Sales & Forecast Engine"
    assert "generated_at" in res
    assert "model" in res
    assert "PL-Central" in res["data"]["branches"]
    assert "PL-North" in res["data"]["branches"]
    assert "PL-South" in res["data"]["branches"]


def test_search_items_alias(protocol):
    res = protocol.search_items("MI-026")
    assert res["source"] is not None
    assert "model" in res
    items = res["data"]["items"]
    assert len(items) >= 1
    assert items[0]["item_id"] == "ITEM-MI-006"


def test_get_item_mapping(protocol):
    res = protocol.get_item_mapping("ITEM-MI-006")
    assert res["data"]["found"] is True
    mapping = res["data"]["mapping"]
    assert "MI-006" in mapping["skus"]
    assert "MiBrand4" in mapping["brands"]
    assert "Milk-Seg2" in mapping["segments"]


def test_get_forecast_grounding(protocol):
    res = protocol.get_forecast(branch="PL-Central", item_id="MI-026", metric="revenue", months=3)
    assert res["model"] in ["Holt", "Prophet", "SES", "Naive"]
    assert res["data"]["found"] is True
    assert res["data"]["item_id"] == "ITEM-MI-006"
    forecast = res["data"]["forecast"]
    assert len(forecast) == 3
    for p in forecast:
        assert "period" in p
        assert "value" in p
        assert "lower" in p
        assert "upper" in p
        assert p["value"] >= 0


def test_get_forecast_quantity_integer(protocol):
    res = protocol.get_forecast(branch="PL-North", item_id="MI-026", metric="quantity", months=3)
    assert res["data"]["found"] is True
    forecast = res["data"]["forecast"]
    for p in forecast:
        assert isinstance(p["value"], int)
        assert isinstance(p["lower"], int)
        assert isinstance(p["upper"], int)


def test_get_sales_data(protocol):
    res = protocol.get_sales_data(branch="PL-Central", item_id="MI-026", limit=5)
    assert res["data"]["returned_count"] <= 5
    assert len(res["data"]["records"]) > 0
    assert res["data"]["records"][0]["region"] == "PL-Central"


def test_audit_log_written(protocol):
    protocol.list_branches()
    assert AUDIT_LOG_PATH.exists()
    with open(AUDIT_LOG_PATH, encoding="utf-8") as f:
        lines = f.readlines()
        assert len(lines) > 0
        last_entry = json.loads(lines[-1])
        assert "timestamp" in last_entry
        assert "actor" in last_entry
        assert "tool" in last_entry
        assert "latency_ms" in last_entry
