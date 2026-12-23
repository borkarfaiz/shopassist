"""The refund rules. These need Postgres. Each test makes its own order with dates relative to today,
because the seeded orders have fixed dates and slowly leave the return window.
"""

import re
import threading
import time
from datetime import datetime, timedelta
from decimal import Decimal

import pytest
from sqlalchemy import select, text

from shopassist.db import get_session
from shopassist.models import Order, Refund
from shopassist.policies import load_chunks
from shopassist.refunds import RETURN_WINDOW_DAYS, RefundNotAllowed, request_refund
from shopassist.seed import seed

ORDER_ID = 9001  # far from the seeded order numbers


@pytest.fixture(autouse=True)
def clean_db():
    seed()  # also empties refunds, through the foreign key to orders
    yield
    seed()


def make_order(status="delivered", delivered_days_ago: int | None = 5, customer_id=1) -> None:
    now = datetime.now()
    delivered = None if delivered_days_ago is None else now - timedelta(days=delivered_days_ago)
    with get_session() as s:
        s.add(
            Order(
                id=ORDER_ID,
                customer_id=customer_id,
                status=status,
                total=Decimal("109.00"),
                created_at=(delivered or now) - timedelta(days=4),
                delivered_at=delivered,
            )
        )


def ask(order_id=ORDER_ID, customer_id=1) -> Refund:
    return request_refund(order_id, customer_id, reason="Too small", conversation_id="conv-1")


def saved_refunds() -> list[Refund]:
    with get_session() as s:
        return list(s.scalars(select(Refund)))


def test_saves_a_pending_request_with_the_orders_total():
    make_order()
    refund = ask()

    [saved] = saved_refunds()
    assert saved.id == refund.id
    assert saved.order_id == ORDER_ID
    assert saved.amount == Decimal("109.00")
    assert saved.reason == "Too small"
    assert saved.conversation_id == "conv-1"
    assert saved.status == "pending"
    assert saved.created_at is not None and saved.decided_at is None


def test_someone_elses_order_looks_like_a_missing_one():
    make_order(customer_id=2)
    with pytest.raises(RefundNotAllowed) as not_yours:
        ask(customer_id=1)
    with pytest.raises(RefundNotAllowed) as missing:
        ask(order_id=99999)
    assert str(not_yours.value).replace(str(ORDER_ID), "N") == str(missing.value).replace("99999", "N")
    assert saved_refunds() == []


@pytest.mark.parametrize(
    ("status", "delivered_days_ago"),
    [
        ("placed", None),
        ("shipped", None),
        ("cancelled", None),
        ("returned", 5),
        ("delivered", None),  # bad data: without a date we can't check the window, so refuse
    ],
)
def test_only_delivered_orders(status, delivered_days_ago):
    make_order(status, delivered_days_ago)
    with pytest.raises(RefundNotAllowed, match="only delivered orders"):
        ask()
    assert saved_refunds() == []


def test_last_day_of_the_window_is_allowed():
    make_order(delivered_days_ago=RETURN_WINDOW_DAYS)
    assert ask().status == "pending"


def test_day_after_the_window_is_refused():
    make_order(delivered_days_ago=RETURN_WINDOW_DAYS + 1)
    with pytest.raises(RefundNotAllowed, match=f"outside the {RETURN_WINDOW_DAYS}-day return window"):
        ask()
    assert saved_refunds() == []


@pytest.mark.parametrize("status", ["pending", "approved", "rejected"])
def test_one_request_per_order_whatever_was_decided(status):
    make_order()
    ask()
    with get_session() as s:
        s.scalar(select(Refund)).status = status
    with pytest.raises(RefundNotAllowed, match="already has a refund request"):
        ask()
    assert len(saved_refunds()) == 1


def test_two_requests_at_once_save_only_one():
    """The case the Python check can't catch: the other request isn't committed yet, so it's invisible."""
    make_order()
    errors = []

    def second_request():
        try:
            ask()
        except Exception as e:
            errors.append(e)

    second = threading.Thread(target=second_request)
    with get_session() as s:
        s.add(Refund(order_id=ORDER_ID, amount=Decimal("109.00"), reason="first", conversation_id="conv-0"))
        s.flush()  # inserted, not committed
        second.start()
        wait_until_insert_is_blocked()
    # Leaving the block commits the first request, which lets the second one continue and fail.
    second.join(timeout=10)

    assert not second.is_alive()
    [error] = errors
    assert isinstance(error, RefundNotAllowed) and "already has a refund request" in str(error)
    assert [r.reason for r in saved_refunds()] == ["first"]


def wait_until_insert_is_blocked() -> None:
    blocked = text(
        "SELECT count(*) FROM pg_stat_activity WHERE datname = current_database() "
        "AND wait_event_type = 'Lock' AND query LIKE 'INSERT INTO refunds%'"
    )
    deadline = time.monotonic() + 10
    while time.monotonic() < deadline:
        with get_session() as s:
            if s.scalar(blocked):
                return
        time.sleep(0.02)
    pytest.fail("The second request never reached its INSERT")


def test_window_matches_the_policy_document():
    # Customers read the document and the code enforces the constant, so they must say the same.
    [window] = [c for c in load_chunks() if c.chunk_id == "returns#return-window"]
    days = {int(n) for n in re.findall(r"(\d+) days", window.text)}
    assert days == {RETURN_WINDOW_DAYS}
