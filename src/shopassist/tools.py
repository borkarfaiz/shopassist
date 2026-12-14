"""Tools the agent can call.

Each tool has three parts:
  1. A JSON schema (TOOLS) that Claude sees. The description is the most important
     prompt you write: it tells the model WHEN and HOW to use the tool.
  2. A Pydantic model that validates what the model sends before it reaches the DB.
  3. A Python function that does the work and returns JSON.

SECURITY: `customer_id` is NOT in any schema. It is passed in by our code from the
logged-in session. The model can never ask for another customer's data.
"""

import json
from decimal import Decimal
from typing import Any

from pydantic import BaseModel, Field, ValidationError
from sqlalchemy import or_, select
from sqlalchemy.orm import selectinload

from shopassist.db import get_session
from shopassist.models import Order, OrderItem, Product

# ---------------------------------------------------------------- 1. schemas for Claude
TOOLS: list[dict[str, Any]] = [
    {
        "name": "search_products",
        "description": (
            "Search the store's product catalog by keyword, optionally filtered by category "
            "and max price. Use this whenever the customer asks about products, prices, "
            "availability, or wants a recommendation. Returns up to `limit` matching "
            "products with price and stock. Categories: audio, computers, home, apparel, fitness."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Keywords, e.g. 'wireless headphones'"},
                "category": {
                    "type": "string",
                    "enum": ["audio", "computers", "home", "apparel", "fitness"],
                },
                "max_price": {"type": "number", "description": "Maximum price in USD"},
                "limit": {"type": "integer", "minimum": 1, "maximum": 10, "default": 5},
            },
            "required": ["query"],
        },
    },
    {
        "name": "get_order",
        "description": (
            "Look up one of the CURRENT customer's orders by order number: status, items, "
            "total, carrier and tracking number. Use this for 'where is my order', delivery "
            "and order-detail questions. If you don't know the order number, call "
            "list_my_orders first instead of guessing."
        ),
        "input_schema": {
            "type": "object",
            "properties": {"order_id": {"type": "integer", "description": "e.g. 1042"}},
            "required": ["order_id"],
        },
    },
    {
        "name": "list_my_orders",
        "description": (
            "List the current customer's most recent orders (number, date, status, total). "
            "Use when the customer refers to an order without giving its number."
        ),
        "input_schema": {
            "type": "object",
            "properties": {"limit": {"type": "integer", "minimum": 1, "maximum": 20, "default": 5}},
        },
    },
]


# ---------------------------------------------------------------- 2. input validation
class SearchProductsInput(BaseModel):
    query: str = Field(min_length=1, max_length=200)
    category: str | None = None
    max_price: float | None = Field(default=None, gt=0)
    limit: int = Field(default=5, ge=1, le=10)


class GetOrderInput(BaseModel):
    order_id: int = Field(gt=0)


class ListMyOrdersInput(BaseModel):
    limit: int = Field(default=5, ge=1, le=20)


# ---------------------------------------------------------------- 3. implementations
def _money(value: Decimal) -> str:
    return f"${value:,.2f}"


def search_products(args: SearchProductsInput, customer_id: int) -> dict:
    # Day 1: simple keyword match. Day 2 replaces this with pgvector semantic search.
    words = [w for w in args.query.lower().split() if len(w) > 2] or [args.query.lower()]
    stmt = select(Product)
    stmt = stmt.where(
        or_(*[Product.name.ilike(f"%{w}%") | Product.description.ilike(f"%{w}%") for w in words])
    )
    if args.category:
        stmt = stmt.where(Product.category == args.category)
    if args.max_price is not None:
        stmt = stmt.where(Product.price <= args.max_price)
    with get_session() as s:
        rows = s.scalars(stmt.order_by(Product.price).limit(args.limit)).all()
        return {
            "results": [
                {
                    "sku": p.sku,
                    "name": p.name,
                    "category": p.category,
                    "price": _money(p.price),
                    "in_stock": p.stock > 0,
                    "description": p.description,
                }
                for p in rows
            ]
        }


def get_order(args: GetOrderInput, customer_id: int) -> dict:
    with get_session() as s:
        order = s.scalar(
            select(Order)
            .options(selectinload(Order.items).selectinload(OrderItem.product))
            # Scoping to customer_id is the authorization check.
            .where(Order.id == args.order_id, Order.customer_id == customer_id)
        )
        if order is None:
            # Same message whether the order doesn't exist or belongs to someone else,
            # so we don't leak which order numbers are real.
            raise LookupError(f"No order #{args.order_id} found on this account.")
        return {
            "order_id": order.id,
            "status": order.status,
            "placed_on": order.created_at.date().isoformat(),
            "shipped_on": order.shipped_at.date().isoformat() if order.shipped_at else None,
            "delivered_on": order.delivered_at.date().isoformat() if order.delivered_at else None,
            "carrier": order.carrier,
            "tracking_number": order.tracking_number,
            "total": _money(order.total),
            "items": [
                {"name": i.product.name, "quantity": i.quantity, "unit_price": _money(i.unit_price)}
                for i in order.items
            ],
        }


def list_my_orders(args: ListMyOrdersInput, customer_id: int) -> dict:
    with get_session() as s:
        orders = s.scalars(
            select(Order)
            .where(Order.customer_id == customer_id)
            .order_by(Order.created_at.desc())
            .limit(args.limit)
        ).all()
        return {
            "orders": [
                {
                    "order_id": o.id,
                    "placed_on": o.created_at.date().isoformat(),
                    "status": o.status,
                    "total": _money(o.total),
                }
                for o in orders
            ]
        }


# ---------------------------------------------------------------- dispatcher
_REGISTRY = {
    "search_products": (SearchProductsInput, search_products),
    "get_order": (GetOrderInput, get_order),
    "list_my_orders": (ListMyOrdersInput, list_my_orders),
}


def execute_tool(name: str, tool_input: dict, customer_id: int) -> tuple[str, bool]:
    """Run a tool. Returns (json_result, is_error). Never raises.

    Errors go back to the model as tool results with is_error=True. The model reads the
    message and can recover (fix its input, ask the user, or apologise) instead of crashing.
    """
    if name not in _REGISTRY:
        return json.dumps({"error": f"Unknown tool '{name}'"}), True
    input_model, fn = _REGISTRY[name]
    try:
        args = input_model.model_validate(tool_input)
    except ValidationError as e:
        return json.dumps(
            {"error": "Invalid input", "details": e.errors(include_url=False)}, default=str
        ), True
    try:
        return json.dumps(fn(args, customer_id)), False
    except LookupError as e:
        return json.dumps({"error": str(e)}), True
    except Exception as e:  # unexpected: don't leak internals to the model
        return json.dumps({"error": f"Internal error in {name}: {type(e).__name__}"}), True
