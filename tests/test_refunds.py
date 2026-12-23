"""The refund rules. These need Postgres. Each test makes its own order with dates relative to today,
because the seeded orders have fixed dates and slowly leave the return window.
"""

import re
import threading
import time
from decimal import Decimal

import pytest
from sqlalchemy import select, text

from shopassist.db import get_session
from shopassist.models import Refund
from shopassist.policies import load_chunks
from shopassist.refunds import (
    RETURN_WINDOW_DAYS,
    RefundAlreadyDecided,
    RefundNotAllowed,
    decide_refund,
    refund_status,
    request_refund,
)
from tests.fakes import ORDER_ID, make_order

pytestmark = pytest.mark.usefixtures("clean_db")


def ask(order_id=ORDER_ID, customer_id=1, conversation_id="conv-1") -> Refund:
    return request_refund(order_id, customer_id, reason="Too small", conversation_id=conversation_id)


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
    with pytest.raises(RefundNotAllowed, match=f"already has a refund request .*{status}"):
        ask(conversation_id="conv-2")
    assert len(saved_refunds()) == 1


def test_repeating_the_request_in_the_same_conversation_returns_the_pending_one():
    make_order()
    assert ask().id == ask().id
    assert len(saved_refunds()) == 1


def test_a_decided_request_is_not_reused_in_the_same_conversation():
    make_order()
    decide_refund(ask().id, approved=False)
    with pytest.raises(RefundNotAllowed, match="status: rejected"):
        ask()


@pytest.mark.parametrize(("approved", "status"), [(True, "approved"), (False, "rejected")])
def test_the_first_decision_stands(approved, status):
    make_order()
    refund = ask()
    decided = decide_refund(refund.id, approved)
    assert decided.status == status and decided.decided_at is not None

    with pytest.raises(RefundAlreadyDecided, match=status):
        decide_refund(refund.id, not approved)
    assert refund_status(refund.id) == status


def test_deciding_on_a_missing_request():
    with pytest.raises(LookupError):
        decide_refund(12345, approved=True)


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
