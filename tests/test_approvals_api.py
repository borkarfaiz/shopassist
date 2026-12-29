"""The staff endpoints (list and decide on refunds), and how the customer's side gets the outcome."""

from datetime import date, datetime, timedelta
from decimal import Decimal

import pytest
from fastapi.testclient import TestClient
from langchain_core.messages import ToolMessage
from langgraph.checkpoint.memory import InMemorySaver
from pydantic import SecretStr

from shopassist.agents import AgentResult
from shopassist.agents.base import Usage
from shopassist.api import app, get_assistant
from shopassist.chat_client import ChatClientError, fetch_conversation, stream_message
from shopassist.config import get_settings
from shopassist.db import get_session
from shopassist.graph import ShopAssistant
from shopassist.locks import conversation_lock
from shopassist.models import Order
from shopassist.refunds import refund_status, request_refund
from tests.fakes import ORDER_ID, ScriptedModel, answer, make_order, tool_call

pytestmark = pytest.mark.usefixtures("clean_db")

STAFF = {"X-Staff-Key": "test-staff-key"}
CUSTOMER = {"X-Customer-Id": "1"}


@pytest.fixture
def assistant():
    ask = tool_call("request_refund", {"order_id": ORDER_ID, "reason": "Too small"}, call_id="refund-1")
    model = ScriptedModel(replies=[ask, answer("Here is the outcome."), answer("Bye!")], routes=["returns"])
    assistant = ShopAssistant(model, InMemorySaver())
    app.dependency_overrides[get_assistant] = lambda: assistant
    yield assistant
    app.dependency_overrides.clear()


@pytest.fixture
def client(assistant, monkeypatch):
    monkeypatch.setattr(get_settings(), "staff_key", SecretStr("test-staff-key"))
    return TestClient(app)


@pytest.fixture
def waiting(client) -> tuple[str, int]:
    """A conversation paused on a refund: (conversation id, refund id)."""
    make_order()
    body = client.post("/chat", json={"message": "Yes, refund it"}, headers=CUSTOMER).json()
    [request] = client.get("/approvals", headers=STAFF).json()
    return body["conversation_id"], request["id"]


def decide(client, refund_id, decision, headers=STAFF):
    return client.post(f"/approvals/{refund_id}", json={"decision": decision}, headers=headers)


def conversation(client, conversation_id, customer_id=1):
    return client.get(f"/conversations/{conversation_id}", headers={"X-Customer-Id": str(customer_id)})


@pytest.mark.parametrize(
    ("configured", "headers", "status"),
    [
        ("test-staff-key", CUSTOMER, 422),  # a customer, without a key
        ("test-staff-key", {"X-Staff-Key": "guess"}, 401),
        ("test-staff-key", {"X-Staff-Key": "\u00e9".encode()}, 401),  # not ASCII: refused, not a crash
        ("", {"X-Staff-Key": ""}, 403),  # STAFF_KEY= left empty must not mean "an empty key works"
        (None, STAFF, 403),
    ],
)
def test_only_staff_can_list_or_decide(client, waiting, monkeypatch, configured, headers, status):
    monkeypatch.setattr(get_settings(), "staff_key", None if configured is None else SecretStr(configured))
    _, refund_id = waiting
    assert client.get("/approvals", headers=headers).status_code == status
    assert decide(client, refund_id, "approved", headers).status_code == status
    assert refund_status(refund_id) == "pending"


def test_the_list_shows_what_staff_need_to_decide(client):
    seeded = 1050  # a seeded order, because those have items; it belongs to customer 2
    with get_session() as s:
        order = s.get(Order, seeded)
        order.delivered_at = datetime.now() - timedelta(days=5)  # keep it inside the window, whatever today is
        name, total = order.customer.name, order.total
        items = [f"{i.quantity} x {i.product.name}" for i in order.items]
    request_refund(seeded, 2, "Wrong colour", "conv-1")

    [shown] = client.get("/approvals", headers=STAFF).json()
    assert (shown["order_id"], shown["customer_id"], shown["customer_name"]) == (seeded, 2, name)
    assert shown["items"] == items and items
    assert Decimal(shown["amount"]) == total
    assert (shown["reason"], shown["status"], shown["decided_at"]) == ("Wrong colour", "pending", None)
    assert shown["delivered_on"] == (date.today() - timedelta(days=5)).isoformat()


@pytest.mark.parametrize("decision", ["approved", "rejected"])
def test_a_decision_reaches_the_customer(client, waiting, decision):
    conversation_id, refund_id = waiting
    before = conversation(client, conversation_id).json()
    assert before["status"] == "waiting_for_approval"

    r = decide(client, refund_id, decision)
    assert r.json() == {"id": refund_id, "status": decision, "conversation": "answered"}

    after = conversation(client, conversation_id).json()
    assert after["status"] == "ready"
    # Only what the customer saw: no tool calls or results.
    assert after["messages"] == [
        {"role": "user", "text": "Yes, refund it"},
        {"role": "assistant", "text": "Here is the outcome."},
    ]
    assert client.get("/approvals", headers=STAFF).json() == []
    [done] = client.get("/approvals", params={"status": decision}, headers=STAFF).json()
    assert done["id"] == refund_id and done["decided_at"]


def test_a_decision_is_final(client, waiting):
    _, refund_id = waiting
    decide(client, refund_id, "rejected")
    assert decide(client, refund_id, "approved").status_code == 409
    assert decide(client, refund_id, "rejected").json()["conversation"] == "not_waiting"  # a double click is harmless
    assert refund_status(refund_id) == "rejected"


def test_the_same_decision_again_retries_telling_the_customer(client, waiting):
    conversation_id, refund_id = waiting
    with conversation_lock(conversation_id):  # e.g. another process is still busy with this conversation
        assert decide(client, refund_id, "approved").json()["conversation"] == "not_told"
    assert refund_status(refund_id) == "approved"  # the decision itself is safe
    assert conversation(client, conversation_id).json()["status"] == "waiting_for_approval"

    assert decide(client, refund_id, "approved").json()["conversation"] == "answered"
    assert conversation(client, conversation_id).json()["status"] == "ready"


def test_staff_see_that_the_chat_waits_for_another_refund(client, waiting, assistant, monkeypatch):
    _, refund_id = waiting
    paused = AgentResult("Waiting.", Usage(), waiting_for_approval=True)
    monkeypatch.setattr(assistant, "continue_after_decision", lambda conversation_id: paused)
    assert decide(client, refund_id, "approved").json()["conversation"] == "waiting_again"


def test_unknown_request_and_invalid_decision(client, waiting):
    _, refund_id = waiting
    assert decide(client, 12345, "approved").status_code == 404
    assert decide(client, refund_id, "maybe").status_code == 422


def test_a_conversation_is_only_shown_to_its_owner(client, waiting):
    conversation_id, _ = waiting
    assert conversation(client, conversation_id, customer_id=2).status_code == 404
    assert conversation(client, "nope").status_code == 404


def test_status_between_the_decision_and_the_answer(client, waiting, assistant):
    # The page may ask while the model is still writing: "ready" would make it show an old message.
    conversation_id, _ = waiting
    result = ToolMessage("{}", tool_call_id="refund-1")
    assistant.graph.update_state(
        assistant._config(conversation_id), {"messages": [result], "refund": None}, as_node="approval"
    )
    assert conversation(client, conversation_id).json()["status"] == "answering"


def test_the_page_client_sees_the_wait_and_the_answer(client):
    make_order()
    *_, (_, reply) = stream_message(client, 1, "Yes, refund it")
    assert reply.waiting_for_approval
    assert fetch_conversation(client, 1, reply.conversation_id).status == "waiting_for_approval"

    [request] = client.get("/approvals", headers=STAFF).json()
    decide(client, request["id"], "approved")
    saved = fetch_conversation(client, 1, reply.conversation_id)
    assert saved.status == "ready" and saved.messages[-1]["text"] == "Here is the outcome."

    with pytest.raises(ChatClientError) as e:
        fetch_conversation(client, 2, reply.conversation_id)
    assert e.value.conversation_lost
