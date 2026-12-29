"""Tool tests. These need the seeded Postgres (docker compose up -d db && seed)."""

import json
from datetime import date

import pytest

from shopassist.seed import seed
from shopassist.tools import execute_tool


@pytest.fixture(scope="module", autouse=True)
def seeded_db():
    seed()


def run(name, tool_input, customer_id=1):
    output, is_error = execute_tool(name, tool_input, customer_id)
    return json.loads(output), is_error


def test_get_order_returns_own_order():
    data, err = run("get_order", {"order_id": 1042})
    assert not err
    assert data["status"] == "shipped"
    assert data["tracking_number"]
    assert {i["name"] for i in data["items"]} >= {"Pulse ANC Wireless Headphones"}


def test_get_order_says_how_long_ago_it_was_delivered():
    # The model doesn't know today's date, so it can't work this out from delivered_on.
    delivered, _ = run("get_order", {"order_id": 1043})
    expected = (date.today() - date.fromisoformat(delivered["delivered_on"])).days
    assert delivered["days_since_delivery"] == expected > 0

    in_transit, _ = run("get_order", {"order_id": 1042})
    assert in_transit["delivered_on"] is None and in_transit["days_since_delivery"] is None


def test_get_order_cannot_read_other_customers_order():
    # Order 1050 belongs to customer 2. Customer 1 must not see it, even if the model asks.
    data, err = run("get_order", {"order_id": 1050}, customer_id=1)
    assert err
    assert "No order #1050" in data["error"]


def test_get_order_rejects_invalid_input():
    data, err = run("get_order", {"order_id": "abc"})
    assert err and data["error"] == "Invalid input"


def test_unknown_tool():
    _, err = run("delete_database", {})
    assert err


def test_search_products_filters_by_price_and_category():
    data, err = run("search_products", {"query": "headphones", "category": "audio", "max_price": 150})
    assert not err
    names = [p["name"] for p in data["results"]]
    assert "Pulse ANC Wireless Headphones" in names
    assert "Aurora Premium ANC Headphones" not in names  # $299, over budget


def test_list_my_orders_only_mine():
    data, err = run("list_my_orders", {"limit": 20}, customer_id=1)
    assert not err
    ids = {o["order_id"] for o in data["orders"]}
    assert {1042, 1043, 1044} <= ids
    assert 1050 not in ids
