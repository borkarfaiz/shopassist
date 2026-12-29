"""What makes the demo safe to leave open: demo customers only, a message limit, and order dates that don't age."""

from datetime import date, datetime, timedelta

import pytest
from fastapi.testclient import TestClient
from langgraph.checkpoint.memory import InMemorySaver
from sqlalchemy import delete, select, update

from shopassist.api import app, get_assistant
from shopassist.config import get_settings
from shopassist.db import get_session
from shopassist.graph import ShopAssistant
from shopassist.limits import MessageLimitReached, count_message
from shopassist.models import Customer, MessageLog, Order
from shopassist.refunds import RETURN_WINDOW_DAYS
from shopassist.seed import refresh_demo_dates
from tests.fakes import ScriptedModel, answer


@pytest.fixture
def limits(monkeypatch):
    """limits(per_minute, per_day) sets the message limit, starting from no messages."""

    def clear():
        with get_session() as s:
            s.execute(delete(MessageLog))

    def set_limits(per_minute=0, per_day=0):
        monkeypatch.setattr(get_settings(), "message_limit_per_minute", per_minute)
        monkeypatch.setattr(get_settings(), "message_limit_per_day", per_day)

    clear()
    yield set_limits
    clear()


@pytest.fixture
def client():
    assistant = ShopAssistant(ScriptedModel(replies=[answer("hello"), answer("hello")]), InMemorySaver())
    app.dependency_overrides[get_assistant] = lambda: assistant
    yield TestClient(app)
    app.dependency_overrides.clear()


def send(client, path="/chat", customer_id=1, conversation_id=None):
    body = {"message": "hi", "conversation_id": conversation_id}
    return client.post(path, json=body, headers={"X-Customer-Id": str(customer_id)})


def age_messages(by: timedelta):
    with get_session() as s:
        s.execute(update(MessageLog).values(created_at=MessageLog.created_at - by))


# ---------------------------------------------------------------- demo customers
def test_only_demo_customers_are_accepted_even_if_the_database_has_others(client):
    with get_session() as s:
        s.add(Customer(id=900, name="Not A Demo", email="real@example.com"))
    try:
        assert send(client, customer_id=900).status_code == 401
    finally:
        with get_session() as s:
            s.execute(delete(Customer).where(Customer.id == 900))


# ---------------------------------------------------------------- message limit
@pytest.mark.parametrize("path", ["/chat", "/chat/stream"])
def test_a_message_over_the_limit_is_refused_with_429(client, limits, path):
    limits(per_minute=1)
    assert send(client, path).status_code == 200
    r = send(client, path, customer_id=2)  # the limit is for everyone together
    assert r.status_code == 429
    assert "1 messages a minute" in r.json()["detail"]
    assert 0 < int(r.headers["Retry-After"]) <= 60


def test_a_wrong_conversation_id_does_not_use_up_the_limit(client, limits):
    limits(per_minute=1)
    assert send(client, conversation_id="nobody-has-this").status_code == 404
    assert send(client).status_code == 200


def test_a_place_frees_up_after_a_minute_and_the_day_limit_still_counts(limits):
    limits(per_minute=1, per_day=2)
    count_message()
    with pytest.raises(MessageLimitReached, match="a minute"):
        count_message()
    age_messages(timedelta(seconds=61))
    count_message()  # the refused one wasn't counted
    age_messages(timedelta(seconds=61))
    with pytest.raises(MessageLimitReached, match="a day") as refused:
        count_message()
    assert 86_000 < refused.value.retry_after < 86_400


def test_messages_older_than_a_day_are_forgotten(limits):
    limits(per_day=1)
    count_message()
    age_messages(timedelta(days=1, seconds=1))
    count_message()
    with get_session() as s:
        assert len(s.scalars(select(MessageLog)).all()) == 1


def test_zero_means_no_limit(limits):
    limits()
    for _ in range(3):
        count_message()


# ---------------------------------------------------------------- order dates
def days_since(order_id: int) -> tuple[int, int | None]:
    """Days since the order was placed and since it was delivered."""
    with get_session() as s:
        o = s.get(Order, order_id)
        delivered = None if o.delivered_at is None else (date.today() - o.delivered_at.date()).days
        return (date.today() - o.created_at.date()).days, delivered


def test_the_seed_counts_back_from_today_and_nothing_is_in_the_future(clean_db):
    assert days_since(1042) == (2, None)
    assert days_since(1043)[0] == 20 and days_since(1043)[1] < RETURN_WINDOW_DAYS
    with get_session() as s:
        for o in s.scalars(select(Order)):
            assert all(d is None or d <= datetime.now() for d in (o.created_at, o.shipped_at, o.delivered_at)), o.id


def test_old_demo_data_is_moved_forward_once(clean_db):
    before = {order_id: days_since(order_id) for order_id in (1042, 1043, 1044, 1050)}
    month = timedelta(days=30)
    with get_session() as s:
        s.execute(
            update(Order).values(
                created_at=Order.created_at - month,
                shipped_at=Order.shipped_at - month,
                delivered_at=Order.delivered_at - month,
            )
        )

    assert refresh_demo_dates() == 30
    assert {order_id: days_since(order_id) for order_id in before} == before
    assert refresh_demo_dates() == 0  # already up to date


def test_sending_a_message_refreshes_the_dates(client, clean_db):
    with get_session() as s:
        s.execute(update(Order).where(Order.id == 1042).values(created_at=Order.created_at - timedelta(days=30)))
    assert send(client).status_code == 200
    assert days_since(1042)[0] == 2
