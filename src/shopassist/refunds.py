"""The refund rules, in code.

The model can ask for a refund, but it never decides whether one is allowed: a prompt can be talked
around, an `if` can't. These rules only decide whether a request may be made. A person then approves
or rejects it, and also judges what code can't see (is the item undamaged? is it a returnable product?).
"""

import logging
from datetime import date

from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from shopassist.db import get_session
from shopassist.models import Order, Refund

# Must match "Return window" in docs/policies/returns.md (test_refunds.py compares the two).
RETURN_WINDOW_DAYS = 45

log = logging.getLogger(__name__)


class RefundNotAllowed(Exception):
    """A refund rule said no. The message is safe to show to the model and the customer."""


def request_refund(order_id: int, customer_id: int, reason: str, conversation_id: str) -> Refund:
    """Check the rules and save a pending request. Raises RefundNotAllowed if a rule says no.

    customer_id and conversation_id come from our session, never from the model.
    """
    try:
        with get_session() as s:
            order = _check_rules(s, order_id, customer_id)
            refund = Refund(
                order_id=order.id,
                amount=order.total,
                reason=reason,
                status="pending",
                conversation_id=conversation_id,
            )
            s.add(refund)
            s.flush()  # send the INSERT now
            s.refresh(refund)  # read back created_at, which Postgres fills in
    except RefundNotAllowed as e:
        log.info("Refund refused for order %s: %s", order_id, e)
        raise
    except IntegrityError as e:
        # Two requests at once can both pass _check_rules. Postgres lets only one INSERT through.
        if e.orig.diag.constraint_name != "uq_refunds_order_id":
            raise
        log.info("Refund refused for order %s: another request got there first", order_id)
        raise _already_requested(order_id) from e
    log.info("Refund %s requested for order %s, waiting for approval", refund.id, order_id)
    return refund


def _check_rules(s: Session, order_id: int, customer_id: int) -> Order:
    # Scoping to customer_id is the authorization check (same as get_order in tools.py).
    order = s.scalar(select(Order).where(Order.id == order_id, Order.customer_id == customer_id))
    if order is None:
        # Same message for "doesn't exist" and "someone else's", so we don't leak which numbers are real.
        raise RefundNotAllowed(f"No order #{order_id} found on this account.")

    if s.scalar(select(Refund.id).where(Refund.order_id == order_id)) is not None:
        raise _already_requested(order_id)

    if order.status != "delivered" or order.delivered_at is None:
        raise RefundNotAllowed(
            f"Order #{order_id} can't be refunded: its status is '{order.status}', and only delivered orders qualify."
        )

    # Whole days, counted the same way as days_since_delivery in get_order, so the two never disagree.
    days = (date.today() - order.delivered_at.date()).days
    if days > RETURN_WINDOW_DAYS:
        raise RefundNotAllowed(
            f"Order #{order_id} was delivered {days} days ago, outside the {RETURN_WINDOW_DAYS}-day return window."
        )
    return order


def _already_requested(order_id: int) -> RefundNotAllowed:
    return RefundNotAllowed(f"Order #{order_id} already has a refund request.")
