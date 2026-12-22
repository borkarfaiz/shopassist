"""Tests for the /chat API. A scripted fake model replaces Gemini/Claude, so no API key is needed.

Conversations are kept in memory here (InMemorySaver); test_graph.py covers the Postgres checkpointer.
The customer check reads the real database (customers 1 and 2 come from the seed script).
"""

import pytest
from fastapi.testclient import TestClient
from langgraph.checkpoint.memory import InMemorySaver

from shopassist.api import app, get_assistant
from shopassist.graph import ShopAssistant
from shopassist.locks import conversation_lock
from tests.fakes import ScriptedModel, answer, tool_call


def assistant_with(*replies) -> ShopAssistant:
    return ShopAssistant(ScriptedModel(replies=list(replies)), InMemorySaver())


@pytest.fixture
def use():
    """use(assistant) makes the API answer with that assistant."""

    def install(assistant: ShopAssistant) -> ShopAssistant:
        app.dependency_overrides[get_assistant] = lambda: assistant
        return assistant

    yield install
    app.dependency_overrides.clear()


@pytest.fixture
def client():
    return TestClient(app)


def send(client, message, customer_id=1, conversation_id=None):
    return client.post(
        "/chat",
        json={"message": message, "conversation_id": conversation_id},
        headers={"X-Customer-Id": str(customer_id)},
    )


def test_new_conversation_returns_id_reply_and_tool_calls(client, use):
    use(assistant_with(tool_call("get_order", {"order_id": 1042}), answer("It shipped.")))
    r = send(client, "Where is my order #1042?")
    assert r.status_code == 200
    body = r.json()
    assert body["conversation_id"]
    assert body["reply"] == "It shipped."
    assert body["tool_calls"] == [{"name": "get_order", "input": {"order_id": 1042}}]
    assert body["agent"] == "order"  # the fake supervisor's default
    assert body["usage"] == {"api_calls": 3, "input_tokens": 23, "output_tokens": 11}  # supervisor included


def test_follow_up_continues_the_same_conversation(client, use):
    use(assistant_with(answer("reply 1"), answer("reply 2")))
    first = send(client, "Where is my order #1042?").json()
    second = send(client, "Which item was cheaper?", conversation_id=first["conversation_id"]).json()

    assert second["conversation_id"] == first["conversation_id"]
    assert second["reply"] == "reply 2"


def test_each_new_conversation_gets_its_own_id(client, use):
    use(assistant_with(answer("a"), answer("b")))
    assert send(client, "hi").json()["conversation_id"] != send(client, "hi").json()["conversation_id"]


def test_customer_cannot_use_another_customers_conversation(client, use):
    use(assistant_with(answer("reply 1")))
    conversation_id = send(client, "Where is my order #1042?", customer_id=1).json()["conversation_id"]
    r = send(client, "What did I just ask?", customer_id=2, conversation_id=conversation_id)
    assert r.status_code == 404  # same answer as a made-up id: don't reveal that it exists


def test_unknown_conversation_id_is_404(client, use):
    use(assistant_with())
    assert send(client, "hello", conversation_id="does-not-exist").status_code == 404


def test_missing_customer_header_is_rejected(client):
    assert client.post("/chat", json={"message": "hello"}).status_code == 422


def test_unknown_customer_is_rejected(client):
    assert send(client, "hello", customer_id=999).status_code == 401


def test_empty_message_is_rejected(client):
    assert send(client, "").status_code == 422


def test_model_error_returns_503_and_keeps_no_conversation(client, use):
    from shopassist.agents import AgentError

    assistant = use(assistant_with(AgentError("Model rate limit reached. Wait a minute and try again.")))
    r = send(client, "hello")
    assert r.status_code == 503
    assert "rate limit" in r.json()["detail"]
    assert list(assistant.checkpointer.list(None)) == []  # a failed first message leaves nothing saved


def test_second_message_while_first_is_running_is_409(client, use):
    use(assistant_with(answer("hi")))
    conversation_id = send(client, "hello").json()["conversation_id"]
    with conversation_lock(conversation_id):  # as if another API process is still answering the first message
        r = send(client, "are you there?", conversation_id=conversation_id)
    assert r.status_code == 409


def test_health(client):
    assert client.get("/health").json() == {"status": "ok"}
