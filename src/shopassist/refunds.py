"""The refund rules, in code.

The model can ask for a refund, but it never decides whether one is allowed: a prompt can be talked
around, an `if` can't. These rules only decide whether a request may be made. A person then approves
or rejects it, and also judges what code can't see (is the item undamaged? is it a returnable product?).
"""

import logging
from datetime import date
from typing import Literal

from sqlalchemy import func, select, update
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session, selectinload

from shopassist.db import get_session
from shopassist.models import Order, OrderItem, Refund

# Must match "Return window" in docs/policies/returns.md (test_refunds.py compares the two).
RETURN_WINDOW_DAYS = 45

log = logging.getLogger(__name__)

Status = Literal["pending", "approved", "rejected"]


class RefundNotAllowed(Exception):
    """A refund rule said no. The message is safe to show to the model and the customer."""


class RefundAlreadyDecided(Exception):
    """Someone already approved or rejected this request. The first decision stands."""

    def __init__(self, refund: Refund):
        super().__init__(f"Refund request {refund.id} was already {refund.status}.")
        self.refund = refund


def request_refund(order_id: int, customer_id: int, reason: str, conversation_id: str) -> Refund:
    """Check the rules and save a pending request. Raises RefundNotAllowed if a rule says no.

    customer_id and conversation_id come from our session, never from the model.

    Safe to repeat: if this conversation already has a pending request for the order, that one is returned.
    It happens when the process dies after saving the request but before the graph saved its pause.
    """
    try:
        with get_session() as s:
            same = select(Refund).where(Refund.order_id == order_id, Refund.conversation_id == conversation_id)
            if existing := s.scalar(same.where(Refund.status == "pending")):
                log.info("Refund %s for order %s was already requested here, using it", existing.id, order_id)
                return existing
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


def decide_refund(refund_id: int, approved: bool) -> Refund:
    """Save a person's decision. Raises LookupError or RefundAlreadyDecided."""
    with get_session() as s:
        # "Only if still pending" is part of the UPDATE, so of two people deciding at once, one wins.
        decided = s.scalar(
            update(Refund)
            .where(Refund.id == refund_id, Refund.status == "pending")
            .values(status="approved" if approved else "rejected", decided_at=func.now())
            .returning(Refund)
        )
        current = decided or s.get(Refund, refund_id)
    # Outside the session: raising inside would roll back, and the error's refund could no longer be read.
    if current is None:
        raise LookupError(f"No refund request {refund_id}.")
    if decided is None:
        raise RefundAlreadyDecided(current)
    log.info("Refund %s for order %s: %s", decided.id, decided.order_id, decided.status)
    return decided


def refund_status(refund_id: int) -> Status:
    with get_session() as s:
        status = s.scalar(select(Refund.status).where(Refund.id == refund_id))
    if status is None:
        raise LookupError(f"No refund request {refund_id}.")
    return status


def refunds_requested_in(conversation_id: str) -> list[Refund]:
    with get_session() as s:
        return list(s.scalars(select(Refund).where(Refund.conversation_id == conversation_id).order_by(Refund.id)))


def list_refunds(status: Status) -> list[Refund]:
    """Requests with this status, oldest first, with the order, customer and items staff need to decide."""
    with get_session() as s:
        order = selectinload(Refund.order)
        return list(
            s.scalars(
                select(Refund)
                .where(Refund.status == status)
                .options(
                    order.selectinload(Order.customer),
                    order.selectinload(Order.items).selectinload(OrderItem.product),
                )
                .order_by(Refund.created_at, Refund.id)
            )
        )


def _check_rules(s: Session, order_id: int, customer_id: int) -> Order:
    # Scoping to customer_id is the authorization check (same as get_order in tools.py).
    order = s.scalar(select(Order).where(Order.id == order_id, Order.customer_id == customer_id))
    if order is None:
        # Same message for "doesn't exist" and "someone else's", so we don't leak which numbers are real.
        raise RefundNotAllowed(f"No order #{order_id} found on this account.")

    if status := s.scalar(select(Refund.status).where(Refund.order_id == order_id)):
        raise _already_requested(order_id, status)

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


def _already_requested(order_id: int, status: str = "pending") -> RefundNotAllowed:
    return RefundNotAllowed(f"Order #{order_id} already has a refund request (status: {status}).")
