"""Load deterministic demo data: customers, a product catalog, and orders.

Run: uv run python -m shopassist.seed   (safe to re-run; it wipes and reloads)

Order dates count back from today. refresh_demo_dates() keeps them that way on a demo that stays up for weeks.
"""

import logging
import random
from datetime import date, datetime, timedelta
from decimal import Decimal

from sqlalchemy import select, text, update

from shopassist.db import get_session
from shopassist.demo import CUSTOMERS, DEMO_CUSTOMERS
from shopassist.logging_setup import setup_logging
from shopassist.models import Customer, Order, OrderItem, Product

# (sku, name, category, description, price, stock)
PRODUCTS = [
    (
        "AUD-001",
        "Pulse ANC Wireless Headphones",
        "audio",
        "Over-ear Bluetooth headphones with active noise cancelling, 40h battery, USB-C charge.",
        "129.00",
        42,
    ),
    (
        "AUD-002",
        "Pulse Buds Pro",
        "audio",
        "True wireless earbuds with ANC, IPX4 sweat resistance and wireless charging case.",
        "89.00",
        120,
    ),
    (
        "AUD-003",
        "StudioMax Wired Headphones",
        "audio",
        "Closed-back wired studio headphones, 50mm drivers, detachable cable.",
        "149.00",
        15,
    ),
    (
        "AUD-004",
        "BoomCube Bluetooth Speaker",
        "audio",
        "Portable waterproof (IP67) speaker, 360-degree sound, 20h battery.",
        "59.00",
        0,
    ),
    (
        "AUD-005",
        "Aurora Premium ANC Headphones",
        "audio",
        "Flagship wireless headphones, adaptive ANC, spatial audio, 30h battery, leather case.",
        "299.00",
        8,
    ),
    (
        "CMP-001",
        "Nimbus 14 Laptop",
        "computers",
        "14-inch ultralight laptop, 16GB RAM, 512GB SSD, 18h battery.",
        "899.00",
        10,
    ),
    (
        "CMP-002",
        "Nimbus 16 Pro Laptop",
        "computers",
        "16-inch laptop for creators, 32GB RAM, 1TB SSD, dedicated GPU.",
        "1599.00",
        4,
    ),
    (
        "CMP-003",
        "TypeRight Mechanical Keyboard",
        "computers",
        "Hot-swappable mechanical keyboard, brown switches, RGB backlight, wireless.",
        "109.00",
        35,
    ),
    (
        "CMP-004",
        "GlideX Wireless Mouse",
        "computers",
        "Ergonomic wireless mouse, silent clicks, 6-month battery.",
        "39.00",
        200,
    ),
    (
        "CMP-005",
        "ViewPro 27 4K Monitor",
        "computers",
        "27-inch 4K IPS monitor, USB-C 65W power delivery, height-adjustable stand.",
        "349.00",
        12,
    ),
    (
        "HOM-001",
        "BrewMaster Drip Coffee Maker",
        "home",
        "12-cup programmable coffee maker with thermal carafe.",
        "79.00",
        25,
    ),
    (
        "HOM-002",
        "AirPure HEPA Air Purifier",
        "home",
        "HEPA H13 air purifier for rooms up to 40 m2, quiet night mode.",
        "189.00",
        18,
    ),
    (
        "HOM-003",
        "CookSmart Air Fryer 5L",
        "home",
        "5-litre digital air fryer, 8 presets, dishwasher-safe basket.",
        "99.00",
        30,
    ),
    (
        "HOM-004",
        "LumaDesk LED Lamp",
        "home",
        "Dimmable LED desk lamp with wireless phone charger base.",
        "45.00",
        60,
    ),
    (
        "APP-001",
        "TrailRunner Running Shoes",
        "apparel",
        "Lightweight trail running shoes with grippy outsole. Sizes 6-12.",
        "119.00",
        50,
    ),
    (
        "APP-002",
        "AllWeather Rain Jacket",
        "apparel",
        "Waterproof breathable shell jacket with packable hood.",
        "139.00",
        22,
    ),
    (
        "APP-003",
        "Everyday Cotton Hoodie",
        "apparel",
        "Heavyweight organic cotton hoodie, relaxed fit.",
        "55.00",
        80,
    ),
    (
        "APP-004",
        "Merino Wool Socks (3-pack)",
        "apparel",
        "Breathable merino socks for hiking and everyday wear.",
        "29.00",
        150,
    ),
    (
        "FIT-001",
        "PulseFit Smartwatch",
        "fitness",
        "GPS smartwatch with heart-rate, sleep tracking and 7-day battery.",
        "199.00",
        27,
    ),
    (
        "FIT-002",
        "FlexCore Yoga Mat",
        "fitness",
        "6mm non-slip yoga mat with carry strap.",
        "35.00",
        90,
    ),
]

log = logging.getLogger("shopassist.seed")  # not __name__: run with `python -m`, that is "__main__"

CARRIERS = ["BlueDart", "Delhivery", "UPS", "FedEx"]
# The order in transit is always this old. refresh_demo_dates() measures how far the data has aged by it.
ANCHOR_ORDER, ANCHOR_AGE_DAYS = 1042, 2
# How old an order must be at least, so that it wasn't shipped or delivered in the future.
MIN_AGE_DAYS = {"shipped": 1, "delivered": 7, "returned": 7}


def _make_order(
    rng: random.Random,
    order_id: int,
    customer_id: int,
    status: str,
    days_ago: int,
    product_ids: list[int],
    prices: dict[int, Decimal],
) -> Order:
    created = datetime.now() - timedelta(days=max(days_ago, MIN_AGE_DAYS.get(status, 0)))
    order = Order(id=order_id, customer_id=customer_id, status=status, total=Decimal("0"), created_at=created)
    total = Decimal("0")
    for pid in product_ids:
        qty = rng.choice([1, 1, 1, 2])
        order.items.append(OrderItem(product_id=pid, quantity=qty, unit_price=prices[pid]))
        total += prices[pid] * qty
    order.total = total
    if status in ("shipped", "delivered", "returned"):
        order.shipped_at = created + timedelta(days=1)
        order.carrier = rng.choice(CARRIERS)
        order.tracking_number = f"TRK{order_id}{rng.randint(10000, 99999)}"
    if status in ("delivered", "returned"):
        order.delivered_at = created + timedelta(days=rng.randint(3, 6))
    return order


def seed() -> None:
    rng = random.Random(42)  # deterministic, so demos and tests are repeatable
    with get_session() as s:
        s.execute(text("TRUNCATE order_items, orders, products, customers RESTART IDENTITY CASCADE"))

        s.add_all(Customer(id=i, name=n, email=e) for i, n, e in CUSTOMERS)
        products = [
            Product(
                id=i,
                sku=sku,
                name=name,
                category=cat,
                description=desc,
                price=Decimal(price),
                stock=stock,
            )
            for i, (sku, name, cat, desc, price, stock) in enumerate(PRODUCTS, start=1)
        ]
        s.add_all(products)
        s.flush()
        prices = {p.id: p.price for p in products}

        orders: list[Order] = []
        # Hand-picked orders used in demos, the README and tests.
        orders.append(_make_order(rng, ANCHOR_ORDER, 1, "shipped", ANCHOR_AGE_DAYS, [1, 4], prices))  # in transit
        orders.append(_make_order(rng, 1043, 1, "delivered", 20, [8], prices))  # delivered
        orders.append(_make_order(rng, 1044, 1, "placed", 0, [6], prices))  # cancellable
        orders.append(_make_order(rng, 1050, 2, "delivered", 10, [19], prices))  # NOT customer 1's

        # Random history for everyone else.
        statuses = ["placed", "shipped", "delivered", "delivered", "delivered", "cancelled"]
        oid = 1001
        for _ in range(36):
            while oid in (1042, 1043, 1044, 1050):
                oid += 1
            pids = rng.sample(range(1, len(PRODUCTS) + 1), k=rng.randint(1, 3))
            orders.append(
                _make_order(
                    rng,
                    oid,
                    rng.randint(1, 5),
                    rng.choice(statuses),
                    rng.randint(0, 90),
                    pids,
                    prices,
                )
            )
            oid += 1

        s.add_all(orders)

    print(f"Seeded {len(CUSTOMERS)} customers, {len(PRODUCTS)} products, {len(orders)} orders.")


def refresh_demo_dates() -> int:
    """Move the demo customers' orders forward, so they are as old today as when they were seeded.

    Without this, a month after seeding nothing is inside the return window any more. Unlike seed(), it deletes
    nothing. Returns how many days the orders moved: 0 on all but the first call of a day.
    """
    with get_session() as s:
        # FOR UPDATE: of two callers at once, the second waits, then sees the new date and moves nothing.
        placed = s.scalar(select(Order.created_at).where(Order.id == ANCHOR_ORDER).with_for_update())
        if placed is None:
            return 0
        days = (date.today() - placed.date()).days - ANCHOR_AGE_DAYS
        if days <= 0:
            return 0
        step = timedelta(days=days)
        s.execute(
            update(Order)
            .where(Order.customer_id.in_(DEMO_CUSTOMERS))
            .values(
                created_at=Order.created_at + step,
                shipped_at=Order.shipped_at + step,  # empty stays empty
                delivered_at=Order.delivered_at + step,
            )
        )
    log.info("Moved the demo orders %d day(s) forward", days)
    return days


if __name__ == "__main__":
    setup_logging()
    seed()
