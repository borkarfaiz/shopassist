"""Tests for the client the Streamlit page uses to call /chat.

FastAPI's TestClient is an httpx.Client, so the client talks to the real API here, with a fake
agent in place of the model (no API key needed). Customers 1 and 2 come from the seed script.
"""

import httpx
import pytest
from fastapi.testclient import TestClient

from shopassist.api import ConversationStore, app, get_store
from shopassist.chat_client import ChatClientError, send_message
from tests.test_api import FailingAgent, FakeAgent


@pytest.fixture
def api():
    store = ConversationStore(agent_factory=FakeAgent)
    app.dependency_overrides[get_store] = lambda: store
    yield TestClient(app)
    app.dependency_overrides.clear()


def test_new_conversation_then_follow_up(api):
    first = send_message(api, customer_id=1, message="Where is my order #1042?")
    assert first.conversation_id
    assert first.reply == "reply 1"
    assert first.tool_calls == [{"name": "get_order", "input": {"order_id": 1042}}]
    assert first.input_tokens == 10 and first.output_tokens == 5

    second = send_message(api, customer_id=1, message="And the price?", conversation_id=first.conversation_id)
    assert second.conversation_id == first.conversation_id
    assert second.reply == "reply 2"


def test_unknown_customer_gives_a_clear_message(api):
    with pytest.raises(ChatClientError, match="Unknown customer") as e:
        send_message(api, customer_id=999999, message="hi")
    assert not e.value.conversation_lost


def test_forgotten_conversation_is_flagged_so_the_page_can_start_over(api):
    # Also what happens after the API restarts: conversations live in its memory.
    with pytest.raises(ChatClientError) as e:
        send_message(api, customer_id=1, message="hi", conversation_id="not-a-real-id")
    assert e.value.conversation_lost


def test_model_errors_are_passed_on(api):
    app.dependency_overrides[get_store] = lambda: ConversationStore(agent_factory=FailingAgent)
    with pytest.raises(ChatClientError, match="free-tier limit"):
        send_message(api, customer_id=1, message="hi")


def test_api_not_running():
    def refuse(request):
        raise httpx.ConnectError("connection refused")

    client = httpx.Client(base_url="http://127.0.0.1:8000", transport=httpx.MockTransport(refuse))
    with pytest.raises(ChatClientError, match="Is the API running"):
        send_message(client, customer_id=1, message="hi")
