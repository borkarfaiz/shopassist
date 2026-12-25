"""Tests for the /chat API. A scripted fake model replaces Gemini/Claude, so no API key is needed.

Conversations are kept in memory here (InMemorySaver); test_graph.py covers the Postgres checkpointer.
The customer check reads the real database (customers 1 and 2 come from the seed script).
"""

import asyncio
import json
import threading

import pytest
from fastapi.testclient import TestClient
from langgraph.checkpoint.memory import InMemorySaver

from shopassist.agents import AgentError
from shopassist.api import ChatRequest, app, chat_stream, get_assistant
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


def test_missing_customer_header_is_rejected(client, use):
    use(assistant_with())  # otherwise the API builds the real one, which needs an API key
    assert client.post("/chat", json={"message": "hello"}).status_code == 422


def test_unknown_customer_is_rejected(client):
    assert send(client, "hello", customer_id=999).status_code == 401


def test_empty_message_is_rejected(client, use):
    use(assistant_with())
    assert send(client, "").status_code == 422


def test_model_error_returns_503_and_keeps_no_conversation(client, use):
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


# ---------------------------------------------------------------- /chat/stream
def stream(client, message, customer_id=1, conversation_id=None) -> list[tuple[str, dict]]:
    """Send a message to /chat/stream and return all its events."""
    r = client.post(
        "/chat/stream",
        json={"message": message, "conversation_id": conversation_id},
        headers={"X-Customer-Id": str(customer_id)},
    )
    assert r.status_code == 200, r.text
    assert r.headers["content-type"].startswith("text/event-stream")
    events = []
    for block in r.text.strip().split("\n\n"):
        event, data = block.split("\n")
        events.append((event.removeprefix("event: "), json.loads(data.removeprefix("data: "))))
    return events


def test_stream_sends_the_id_then_the_text_then_the_same_body_as_chat(client, use):
    use(assistant_with(tool_call("get_order", {"order_id": 1042}), answer("It shipped\nyesterday.")))
    events = stream(client, "Where is my order #1042?")

    assert [name for name, _ in events] == ["conversation", "token", "token", "token", "done"]
    # Only the answer's text: not the supervisor's "order", and not the tool's result.
    assert "".join(data["text"] for name, data in events if name == "token") == "It shipped\nyesterday."
    assert events[-1][1] == {
        "conversation_id": events[0][1]["conversation_id"],
        "agent": "order",
        "reply": "It shipped\nyesterday.",
        "tool_calls": [{"name": "get_order", "input": {"order_id": 1042}}],
        "waiting_for_approval": False,
        "usage": {"api_calls": 3, "input_tokens": 23, "output_tokens": 11},
    }


def test_stream_and_chat_share_conversations(client, use):
    use(assistant_with(answer("reply 1"), answer("reply 2")))
    conversation_id = stream(client, "hello")[0][1]["conversation_id"]
    r = send(client, "and?", conversation_id=conversation_id)
    assert r.json()["reply"] == "reply 2"


def test_stream_refuses_another_customers_conversation_before_it_starts(client, use):
    use(assistant_with(answer("reply 1")))
    conversation_id = stream(client, "hello", customer_id=1)[0][1]["conversation_id"]
    r = client.post(
        "/chat/stream",
        json={"message": "What did I just ask?", "conversation_id": conversation_id},
        headers={"X-Customer-Id": "2"},
    )
    assert r.status_code == 404


def test_stream_reports_a_failed_first_message_and_that_the_conversation_is_gone(client, use):
    assistant = use(assistant_with(AgentError("Model rate limit reached.")))
    events = stream(client, "hello")
    assert [name for name, _ in events] == ["conversation", "error"]
    assert events[-1][1] == {"status": 503, "detail": "Model rate limit reached.", "conversation_lost": True}
    assert list(assistant.checkpointer.list(None)) == []


def test_stream_that_fails_halfway_keeps_the_earlier_conversation(client, use):
    use(
        assistant_with(
            answer("reply 1"),
            tool_call("get_order", {"order_id": 1042}, text="Checking."),
            AgentError("Model rate limit reached."),
            answer("reply 2"),
        )
    )
    conversation_id = stream(client, "hello")[0][1]["conversation_id"]
    events = stream(client, "Where is #1042?", conversation_id=conversation_id)
    assert [name for name, _ in events] == ["conversation", "token", "error"]
    assert events[-1][1]["conversation_lost"] is False
    assert stream(client, "Where is #1042?", conversation_id=conversation_id)[-1][1]["reply"] == "reply 2"


def test_stream_hides_the_details_of_an_unexpected_error(client, use):
    use(assistant_with(answer("never sent"))).chat = lambda *args, **kwargs: 1 / 0
    event, data = stream(client, "hello")[-1]
    assert event == "error" and data["status"] == 500 and "division" not in data["detail"]


def test_second_stream_while_first_is_running_is_busy(client, use):
    use(assistant_with(answer("hi")))
    conversation_id = stream(client, "hello")[0][1]["conversation_id"]
    with conversation_lock(conversation_id):
        event, data = stream(client, "are you there?", conversation_id=conversation_id)[-1]
    assert event == "error" and data["status"] == 409 and data["conversation_lost"] is False


def test_answer_is_saved_even_if_the_client_stops_listening(use):
    # Calls the endpoint directly and reads one event, like a page that gives up right after the id arrived.
    # (TestClient can't disconnect halfway: it collects the whole response first.)
    client_left = threading.Event()
    assistant = use(assistant_with(answer("reply 1")))
    real_chat = assistant.chat

    def chat_after_the_client_left(*args, **kwargs):
        client_left.wait(timeout=10)
        return real_chat(*args, **kwargs)

    assistant.chat = chat_after_the_client_left
    response = chat_stream(ChatRequest(message="hello"), customer_id=1, assistant=assistant)

    async def read_the_id_and_leave() -> str:
        first = await anext(response.body_iterator)
        await response.body_iterator.aclose()
        return json.loads(first.split("data: ")[1])["conversation_id"]

    conversation_id = asyncio.run(read_the_id_and_leave())
    answering = next(t for t in threading.enumerate() if t.name == f"answer-{conversation_id}")
    client_left.set()  # only now does the assistant start answering
    answering.join(timeout=10)

    messages = assistant.graph.get_state(assistant._config(conversation_id)).values.get("messages", [])
    assert [m.text for m in messages] == ["hello", "reply 1"]


def test_health(client):
    assert client.get("/health").json() == {"status": "ok"}
