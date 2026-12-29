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
import logging
import re
from datetime import date
from decimal import Decimal
from typing import Any

from pydantic import BaseModel, Field, ValidationError
from sqlalchemy import Select, func, or_, select
from sqlalchemy.orm import Session, selectinload

from shopassist import embeddings, policies
from shopassist.config import get_settings
from shopassist.db import get_session
from shopassist.models import Order, OrderItem, PolicyChunk, Product, ProductEmbedding, Refund
from shopassist.refunds import RefundNotAllowed, request_refund

# Cosine distance runs from 0 (same meaning) to 2 (opposite). Products further than this from the
# question are left out, because vector search always finds a "nearest" product, relevant or not.
# Measured on our catalog with gemini-embedding-001: good matches 0.22-0.41, junk ("pizza") 0.43+.
# The ranges overlap, so re-measure after changing the embedding model or the catalog.
MAX_DISTANCE = 0.40
# The same idea for policy sections. Measured with gemini-embedding-001: right sections 0.23-0.36,
# questions the documents don't cover 0.37-0.41. Kept generous on purpose: a missed section makes the
# agent wrongly say "I don't know", while an extra one is harmless because the prompt tells the model
# to answer only from sections that actually answer the question.
POLICY_MAX_DISTANCE = 0.40

log = logging.getLogger(__name__)

# ---------------------------------------------------------------- 1. schemas for Claude
TOOLS: list[dict[str, Any]] = [
    {
        "name": "search_products",
        "description": (
            "Search the store's product catalog by meaning, optionally filtered by category "
            "and max price. Use this whenever the customer asks about products, prices, "
            "availability, or wants a recommendation. Describe what they need in plain words, "
            "e.g. 'quiet headphones for travel'. Returns up to `limit` products, closest match first, "
            "with price and stock. Categories: audio, computers, home, apparel, fitness."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "What the customer is looking for, e.g. 'wireless headphones'",
                },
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
            "total, carrier, tracking number and refund request. Use this for 'where is my order', delivery "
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
        "name": "search_policies",
        "description": (
            "Search the store's policy and help documents: returns and refunds, shipping and delivery, "
            "warranty, payment, and how to order, change or cancel an order on the website, and how to "
            "contact support. Use this for ANY question about how the store works. Describe the question "
            "in plain words, e.g. 'return opened headphones'. Returns the closest sections with their "
            "document name. An empty list means the documents don't cover it."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "The customer's question in plain words"},
                "limit": {"type": "integer", "minimum": 1, "maximum": 5, "default": 3},
            },
            "required": ["query"],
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

# Kept out of TOOLS: after this one the agent must stop and wait for a person. Only the graph can do that,
# so the hand-written day 1 agents, which offer all of TOOLS, don't get it.
REFUND_TOOL: dict[str, Any] = {
    "name": "request_refund",
    "description": (
        "Request a refund for one of the CURRENT customer's orders. Always the whole order, never part of it. "
        "Our team must approve it, and the result tells you what they decided. Call this only after the "
        "customer has clearly confirmed that they want this order refunded. Request one order at a time."
    ),
    "input_schema": {
        "type": "object",
        "properties": {
            "order_id": {"type": "integer", "description": "e.g. 1042"},
            "reason": {
                "type": "string",
                "description": "Why the customer wants a refund, as close to their own words as possible",
            },
        },
        "required": ["order_id", "reason"],
    },
}


# ---------------------------------------------------------------- 2. input validation
class SearchProductsInput(BaseModel):
    query: str = Field(min_length=1, max_length=200)
    category: str | None = None
    max_price: float | None = Field(default=None, gt=0)
    limit: int = Field(default=5, ge=1, le=10)


class SearchPoliciesInput(BaseModel):
    query: str = Field(min_length=1, max_length=200)
    limit: int = Field(default=3, ge=1, le=5)


class GetOrderInput(BaseModel):
    order_id: int = Field(gt=0)


class ListMyOrdersInput(BaseModel):
    limit: int = Field(default=5, ge=1, le=20)


class RequestRefundInput(BaseModel):
    order_id: int = Field(gt=0)
    reason: str = Field(min_length=1, max_length=500)


# ---------------------------------------------------------------- 3. implementations
def _money(value: Decimal) -> str:
    return f"${value:,.2f}"


def search_products(args: SearchProductsInput, customer_id: int) -> dict:
    """Search by meaning (embeddings + pgvector); fall back to keywords if that's unavailable."""
    with get_session() as s:
        query_vector = _embed_query_or_none(args.query)
        if query_vector is not None and _products_are_embedded(s):
            rows, mode = _search_by_meaning(s, args, query_vector), "meaning"
        else:
            rows, mode = _search_by_keyword(s, args), "keyword"
        log.info(
            "search_products: mode=%s, query=%r, category=%s, max_price=%s -> %d result(s)",
            mode,
            args.query,
            args.category,
            args.max_price,
            len(rows),
        )
        return {
            "search_mode": mode,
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
            ],
        }


def _embed_query_or_none(query: str) -> list[float] | None:
    try:
        return embeddings.embed_query(query)
    except embeddings.EmbeddingError as e:
        log.warning("Search by meaning unavailable, using keywords: %s", e)
        return None


def _products_are_embedded(s: Session) -> bool:
    model = get_settings().gemini_embedding_model
    count = s.scalar(select(func.count()).select_from(ProductEmbedding).where(ProductEmbedding.model == model))
    if not count:
        log.warning("No product vectors for %s, using keywords. Run: python -m shopassist.embed_products", model)
    return bool(count)


def _search_by_meaning(s: Session, args: SearchProductsInput, query_vector: list[float]) -> list[Product]:
    distance = ProductEmbedding.embedding.cosine_distance(query_vector)  # SQL: embedding <=> :query
    stmt = (
        select(Product, distance.label("distance"))
        .join(ProductEmbedding, ProductEmbedding.sku == Product.sku)
        .where(ProductEmbedding.model == get_settings().gemini_embedding_model)
    )
    # Take the nearest few, then apply the cut-off here (same result as filtering in SQL, since they are
    # sorted), so the log can also show the products that just missed it.
    nearest = s.execute(_filter(stmt, args).order_by(distance).limit(args.limit)).all()
    log.info(
        "Nearest by meaning (cut-off %.2f): %s",
        MAX_DISTANCE,
        ", ".join(f"{p.name} {d:.3f}{'' if d <= MAX_DISTANCE else ' (too far)'}" for p, d in nearest) or "none",
    )
    return [p for p, d in nearest if d <= MAX_DISTANCE]


def _search_by_keyword(s: Session, args: SearchProductsInput) -> list[Product]:
    words = [w for w in args.query.lower().split() if len(w) > 2] or [args.query.lower()]
    stmt = select(Product).where(
        or_(*[Product.name.ilike(f"%{w}%") | Product.description.ilike(f"%{w}%") for w in words])
    )
    return list(s.scalars(_filter(stmt, args).order_by(Product.price).limit(args.limit)))


def _filter(stmt: Select, args: SearchProductsInput) -> Select:
    if args.category:
        stmt = stmt.where(Product.category == args.category)
    if args.max_price is not None:
        stmt = stmt.where(Product.price <= args.max_price)
    return stmt


def search_policies(args: SearchPoliciesInput, customer_id: int) -> dict:
    """Same pattern as search_products: by meaning, falling back to keywords if that's unavailable."""
    with get_session() as s:
        query_vector = _embed_query_or_none(args.query)
        if query_vector is not None and _policies_are_embedded(s):
            results, mode = _search_policies_by_meaning(s, args, query_vector), "meaning"
        else:
            results, mode = _search_policies_by_keyword(args), "keyword"
    log.info(
        "search_policies: mode=%s, query=%r -> %s",
        mode,
        args.query,
        ", ".join(f"{r['document']} > {r['section']}" for r in results) or "no results",
    )
    return {"search_mode": mode, "results": results}


def _policies_are_embedded(s: Session) -> bool:
    model = get_settings().gemini_embedding_model
    count = s.scalar(select(func.count()).select_from(PolicyChunk).where(PolicyChunk.model == model))
    if not count:
        log.warning("No policy vectors for %s, using keywords. Run: python -m shopassist.embed_policies", model)
    return bool(count)


def _search_policies_by_meaning(s: Session, args: SearchPoliciesInput, query_vector: list[float]) -> list[dict]:
    distance = PolicyChunk.embedding.cosine_distance(query_vector)
    stmt = (
        select(PolicyChunk, distance.label("distance"))
        .where(PolicyChunk.model == get_settings().gemini_embedding_model)
        .order_by(distance)
        .limit(args.limit)
    )
    nearest = s.execute(stmt).all()
    log.info(
        "Nearest policy sections (cut-off %.2f): %s",
        POLICY_MAX_DISTANCE,
        ", ".join(f"{c.section} {d:.3f}{'' if d <= POLICY_MAX_DISTANCE else ' (too far)'}" for c, d in nearest)
        or "none",
    )
    return [_policy_result(c.document, c.section, c.content) for c, d in nearest if d <= POLICY_MAX_DISTANCE]


def _search_policies_by_keyword(args: SearchPoliciesInput) -> list[dict]:
    """Read the Markdown files directly, so this works even before anything is embedded."""
    words = [w for w in re.findall(r"[a-z0-9]+", args.query.lower()) if len(w) > 2]
    scored = []
    for chunk in policies.load_chunks():
        heading, text = chunk.section.lower(), chunk.text.lower()
        # A word in the heading ("Refunds") says more than the same word somewhere in the text.
        score = sum(2 * (word in heading) + (word in text) for word in words)
        if score:
            scored.append((score, chunk))
    scored.sort(key=lambda pair: pair[0], reverse=True)  # sort is stable: ties keep document order
    return [_policy_result(c.document, c.section, c.text) for _, c in scored[: args.limit]]


def _policy_result(document: str, section: str, text: str) -> dict:
    return {"document": document, "section": section, "text": text}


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
        refund = s.scalar(select(Refund).where(Refund.order_id == order.id))  # the order is this customer's
        return {
            "order_id": order.id,
            "status": order.status,
            "placed_on": order.created_at.date().isoformat(),
            "shipped_on": order.shipped_at.date().isoformat() if order.shipped_at else None,
            "delivered_on": order.delivered_at.date().isoformat() if order.delivered_at else None,
            # The model doesn't know today's date, so without this it guesses whether a return window is still open.
            "days_since_delivery": (date.today() - order.delivered_at.date()).days if order.delivered_at else None,
            "carrier": order.carrier,
            "tracking_number": order.tracking_number,
            "total": _money(order.total),
            "refund": {"status": refund.status, "amount": _money(refund.amount)} if refund else None,
            "items": [
                {"name": i.product.name, "quantity": i.quantity, "unit_price": _money(i.unit_price)}
                for i in order.items
            ],
        }


def list_my_orders(args: ListMyOrdersInput, customer_id: int) -> dict:
    with get_session() as s:
        orders = s.scalars(
            select(Order).where(Order.customer_id == customer_id).order_by(Order.created_at.desc()).limit(args.limit)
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
    "search_policies": (SearchPoliciesInput, search_policies),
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
        return _invalid_input(e), True
    try:
        return json.dumps(fn(args, customer_id)), False
    except LookupError as e:
        return json.dumps({"error": str(e)}), True
    except Exception as e:  # unexpected: don't leak internals to the model
        return json.dumps({"error": f"Internal error in {name}: {type(e).__name__}"}), True


def execute_refund_request(tool_input: dict, customer_id: int, conversation_id: str) -> Refund | str:
    """Run request_refund. Returns the saved request, or the error for the model as JSON. Never raises.

    Apart from execute_tool, because success isn't a result yet: the graph waits for the decision first.
    """
    try:
        args = RequestRefundInput.model_validate(tool_input)
        return request_refund(args.order_id, customer_id, args.reason, conversation_id)
    except ValidationError as e:
        return _invalid_input(e)
    except RefundNotAllowed as e:
        return json.dumps({"error": str(e)})
    except Exception as e:  # unexpected: don't leak internals to the model
        log.error("request_refund failed", exc_info=e)
        return json.dumps({"error": f"Internal error in request_refund: {type(e).__name__}"})


def _invalid_input(e: ValidationError) -> str:
    return json.dumps({"error": "Invalid input", "details": e.errors(include_url=False)}, default=str)
