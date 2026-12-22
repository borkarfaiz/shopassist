"""Tests for the client the Streamlit page uses to call /chat.

FastAPI's TestClient is an httpx.Client, so the client talks to the real API here, with a scripted
fake model in place of Gemini/Claude (no API key needed). Customers 1 and 2 come from the seed script.
"""

import httpx
import pytest
from fastapi.testclient import TestClient
from langgraph.checkpoint.memory import InMemorySaver

from shopassist.agents import AgentError
from shopassist.api import app, get_assistant
from shopassist.chat_client import ChatClientError, make_client, send_message
from shopassist.graph import ShopAssistant
from tests.fakes import ScriptedModel, answer, tool_call


def answer_with(*replies) -> None:
    assistant = ShopAssistant(ScriptedModel(replies=list(replies)), InMemorySaver())
    app.dependency_overrides[get_assistant] = lambda: assistant


@pytest.fixture
def api():
    answer_with(tool_call("get_order", {"order_id": 1042}), answer("reply 1"), answer("reply 2"))
    yield TestClient(app)
    app.dependency_overrides.clear()


def test_new_conversation_then_follow_up(api):
    first = send_message(api, customer_id=1, message="Where is my order #1042?")
    assert first.conversation_id
    assert first.reply == "reply 1"
    assert first.tool_calls == [{"name": "get_order", "input": {"order_id": 1042}}]
    assert first.input_tokens == 23 and first.output_tokens == 11  # supervisor included

    second = send_message(api, customer_id=1, message="And the price?", conversation_id=first.conversation_id)
    assert second.conversation_id == first.conversation_id
    assert second.reply == "reply 2"


def test_unknown_customer_gives_a_clear_message(api):
    with pytest.raises(ChatClientError, match="Unknown customer") as e:
        send_message(api, customer_id=999999, message="hi")
    assert not e.value.conversation_lost


def test_forgotten_conversation_is_flagged_so_the_page_can_start_over(api):
    # E.g. a conversation that was deleted, or one from a different database.
    with pytest.raises(ChatClientError) as e:
        send_message(api, customer_id=1, message="hi", conversation_id="not-a-real-id")
    assert e.value.conversation_lost


def test_model_errors_are_passed_on(api):
    answer_with(AgentError("Model rate limit reached. Wait a minute and try again."))
    with pytest.raises(ChatClientError, match="rate limit"):
        send_message(api, customer_id=1, message="hi")


def test_api_not_running():
    def refuse(request):
        raise httpx.ConnectError("connection refused")

    client = httpx.Client(base_url="http://127.0.0.1:8000", transport=httpx.MockTransport(refuse))
    with pytest.raises(ChatClientError, match="Is the API running"):
        send_message(client, customer_id=1, message="hi")


def test_the_page_timeout_can_be_changed():
    # The VS Code config raises it, so a breakpoint in the API doesn't make the page give up.
    assert make_client("http://127.0.0.1:8000", timeout=3600).timeout.read == 3600
