"""Tests for the /chat API. A fake agent replaces the model, so no API key is needed.

The customer check reads the real database (customers 1 and 2 come from the seed script).
"""

import pytest
from fastapi.testclient import TestClient

from shopassist.agents import AgentError, AgentResult
from shopassist.agents.base import ToolCall, Usage
from shopassist.api import ConversationStore, app, get_store


class FakeAgent:
    """Remembers what it was told, like the real agent's history."""

    def __init__(self, customer_id: int):
        self.customer_id = customer_id
        self.messages: list[str] = []

    def chat(self, text: str, on_event=None) -> AgentResult:
        self.messages.append(text)
        return AgentResult(
            text=f"reply {len(self.messages)}",
            usage=Usage(input_tokens=10, output_tokens=5, api_calls=1),
            tool_calls=[ToolCall("call-1", "get_order", {"order_id": 1042})],
        )


class FailingAgent(FakeAgent):
    def chat(self, text: str, on_event=None) -> AgentResult:
        raise AgentError("Gemini free-tier limit reached. Wait a minute and try again.")


@pytest.fixture
def store():
    return ConversationStore(agent_factory=FakeAgent)


@pytest.fixture
def client(store):
    app.dependency_overrides[get_store] = lambda: store
    yield TestClient(app)
    app.dependency_overrides.clear()


def send(client, message, customer_id=1, conversation_id=None):
    return client.post(
        "/chat",
        json={"message": message, "conversation_id": conversation_id},
        headers={"X-Customer-Id": str(customer_id)},
    )


def test_new_conversation_returns_id_reply_and_tool_calls(client):
    r = send(client, "Where is my order #1042?")
    assert r.status_code == 200
    body = r.json()
    assert body["conversation_id"]
    assert body["reply"] == "reply 1"
    assert body["tool_calls"] == [{"name": "get_order", "input": {"order_id": 1042}}]
    assert body["usage"] == {"api_calls": 1, "input_tokens": 10, "output_tokens": 5}


def test_follow_up_continues_the_same_conversation(client, store):
    first = send(client, "Where is my order #1042?").json()
    second = send(client, "Which item was cheaper?", conversation_id=first["conversation_id"]).json()

    assert second["conversation_id"] == first["conversation_id"]
    assert second["reply"] == "reply 2"
    agent = store.get(first["conversation_id"], customer_id=1).agent
    assert agent.messages == ["Where is my order #1042?", "Which item was cheaper?"]


def test_each_new_conversation_starts_empty(client):
    a = send(client, "hi").json()
    b = send(client, "hi").json()
    assert a["conversation_id"] != b["conversation_id"]
    assert b["reply"] == "reply 1"


def test_customer_cannot_use_another_customers_conversation(client):
    conversation_id = send(client, "Where is my order #1042?", customer_id=1).json()["conversation_id"]
    r = send(client, "What did I just ask?", customer_id=2, conversation_id=conversation_id)
    assert r.status_code == 404  # same answer as a made-up id: don't reveal that it exists


def test_unknown_conversation_id_is_404(client):
    assert send(client, "hello", conversation_id="does-not-exist").status_code == 404


def test_missing_customer_header_is_rejected(client):
    assert client.post("/chat", json={"message": "hello"}).status_code == 422


def test_unknown_customer_is_rejected(client):
    assert send(client, "hello", customer_id=999).status_code == 401


def test_empty_message_is_rejected(client):
    assert send(client, "").status_code == 422


def test_agent_error_returns_503_and_keeps_no_conversation(client, store):
    store.agent_factory = FailingAgent
    r = send(client, "hello")
    assert r.status_code == 503
    assert "free-tier limit" in r.json()["detail"]
    assert store.count() == 0  # a failed first message doesn't leave an empty conversation behind


def test_second_message_while_first_is_running_is_409(client, store):
    conversation_id = send(client, "hello").json()["conversation_id"]
    conversation = store.get(conversation_id, customer_id=1)
    with conversation.lock:  # pretend the first message is still being answered
        r = send(client, "are you there?", conversation_id=conversation_id)
    assert r.status_code == 409


def test_health(client):
    assert client.get("/health").json() == {"status": "ok"}
