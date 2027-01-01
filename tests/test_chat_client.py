"""Tests for the client the Streamlit page uses to call /chat/stream.

FastAPI's TestClient is an httpx.Client, so the client talks to the real API here, with a scripted
fake model in place of Gemini/Claude (no API key needed). Customers 1 and 2 come from the seed script.
"""

import logging

import httpx
import pytest
from fastapi.testclient import TestClient
from langgraph.checkpoint.memory import InMemorySaver

from shopassist import chat_client
from shopassist.agents import AgentError
from shopassist.api import app, get_assistant
from shopassist.chat_client import (
    ChatClientError,
    ChatReply,
    api_awake,
    fetch_conversation,
    make_client,
    stream_message,
    wait_until_awake,
)
from shopassist.graph import ShopAssistant
from tests.fakes import ScriptedModel, answer, tool_call


def answer_with(*replies) -> None:
    assistant = ShopAssistant(ScriptedModel(replies=list(replies)), InMemorySaver())
    app.dependency_overrides[get_assistant] = lambda: assistant


def send(client, customer_id, message, conversation_id=None) -> tuple[ChatReply, list[str]]:
    """The final reply and the pieces of text that came before it. The conversation id must come first."""
    (kind, first_id), *pieces, (last, reply) = stream_message(client, customer_id, message, conversation_id)
    assert kind == "conversation" and last == "done" and first_id == reply.conversation_id
    return reply, [text for _, text in pieces]


def client_answering(body) -> httpx.Client:
    """A client whose server answers with these bytes."""
    transport = httpx.MockTransport(lambda request: httpx.Response(200, content=body))
    return httpx.Client(base_url="http://api", transport=transport)


@pytest.fixture
def api():
    answer_with(tool_call("get_order", {"order_id": 1042}), answer("reply 1"), answer("reply 2"))
    yield TestClient(app)
    app.dependency_overrides.clear()


def test_new_conversation_then_follow_up(api):
    first, pieces = send(api, customer_id=1, message="Where is my order #1042?")
    assert pieces == ["reply ", "1"]
    assert first.conversation_id
    assert first.reply == "reply 1"
    assert first.tool_calls == [{"name": "get_order", "input": {"order_id": 1042}}]
    assert first.input_tokens == 23 and first.output_tokens == 11  # supervisor included

    second, _ = send(api, customer_id=1, message="And the price?", conversation_id=first.conversation_id)
    assert second.conversation_id == first.conversation_id
    assert second.reply == "reply 2"


@pytest.mark.parametrize(("level", "visible"), [("DEBUG", True), ("INFO", False)])
def test_streamed_text_is_logged_only_at_debug(api, caplog, level, visible):
    # The page's client and the API run in this process, so this covers the logs of both.
    caplog.set_level(getattr(logging, level), logger="shopassist")
    answer_with(answer("Ships to Elm Street."))
    send(api, customer_id=1, message="Where is it?")
    assert ("Elm" in caplog.text) == visible
    assert "first piece of text" in caplog.text and "Stream ended" in caplog.text


def test_unknown_customer_gives_a_clear_message(api):
    with pytest.raises(ChatClientError, match="Unknown customer") as e:
        send(api, customer_id=999999, message="hi")
    assert not e.value.conversation_lost


def test_forgotten_conversation_is_flagged_so_the_page_can_start_over(api):
    # E.g. a conversation that was deleted, or one from a different database.
    with pytest.raises(ChatClientError) as e:
        send(api, customer_id=1, message="hi", conversation_id="not-a-real-id")
    assert e.value.conversation_lost


def test_model_errors_are_passed_on(api):
    answer_with(AgentError("Model rate limit reached. Wait a minute and try again."))
    with pytest.raises(ChatClientError, match="rate limit"):
        send(api, customer_id=1, message="hi")


def test_failed_first_message_is_flagged_so_the_page_drops_its_id(api):
    answer_with(AgentError("Model rate limit reached."))
    events = stream_message(api, 1, "hi")
    assert next(events)[0] == "conversation"
    with pytest.raises(ChatClientError) as e:
        next(events)
    assert e.value.conversation_lost


def test_the_id_is_known_even_if_the_answer_takes_too_long():
    def slow_answer():
        yield b'event: conversation\ndata: {"conversation_id": "abc"}\n\n'
        raise httpx.ReadTimeout("no text for too long")

    events = stream_message(client_answering(slow_answer()), 1, "hi")
    assert next(events) == ("conversation", "abc")
    with pytest.raises(ChatClientError, match="too long") as e:
        next(events)
    assert not e.value.conversation_lost  # the page keeps the id, so the next message continues this conversation


@pytest.mark.parametrize("broken", [True, False])
def test_a_stream_that_stops_halfway_is_an_error(broken):
    def half_an_answer():
        yield b'event: conversation\ndata: {"conversation_id": "abc"}\n\n'
        yield b'event: token\ndata: {"text": "It shi"}\n\n'
        if broken:
            raise httpx.RemoteProtocolError("peer closed connection")

    with pytest.raises(ChatClientError, match="connection was lost"):
        list(stream_message(client_answering(half_an_answer()), 1, "hi"))


def test_api_not_running():
    def refuse(request):
        raise httpx.ConnectError("connection refused")

    client = httpx.Client(base_url="http://127.0.0.1:8000", transport=httpx.MockTransport(refuse))
    with pytest.raises(ChatClientError, match="Is the API running"):
        send(client, customer_id=1, message="hi")


def host_answering(*replies) -> tuple[httpx.Client, list[str]]:
    """A free host in front of the API: it gives these replies in turn, and repeats the last. Also the calls it got."""
    calls = []

    def handler(request):
        reply = replies[min(len(calls), len(replies) - 1)]
        calls.append(f"{request.method} {request.url.path}")
        if isinstance(reply, Exception):
            raise reply
        return httpx.Response(reply)

    return httpx.Client(base_url="http://api", transport=httpx.MockTransport(handler)), calls


def test_keeps_calling_until_the_api_is_awake(monkeypatch):
    monkeypatch.setattr(chat_client, "RETRY_SECONDS", 0)
    # As seen on Render: the first call is turned away, then it's starting, or a call is kept waiting.
    client, calls = host_answering(502, 503, httpx.ReadTimeout("still starting"), 200)
    wait_until_awake(client, give_up_after=60)
    assert calls == ["GET /health"] * 4


def test_gives_up_on_an_api_that_stays_asleep(monkeypatch):
    monkeypatch.setattr(chat_client, "RETRY_SECONDS", 0.01)
    client, calls = host_answering(502)
    with pytest.raises(ChatClientError, match="didn't wake up"):
        wait_until_awake(client, give_up_after=0.1)
    assert len(calls) > 1


def test_an_api_that_is_not_running_is_not_waited_for():
    client, _ = host_answering(httpx.ConnectError("connection refused"))
    assert api_awake(client)  # so the page sends the message, and shows test_api_not_running's error at once


def test_the_real_api_counts_as_awake(api):
    assert api.get("/health").status_code not in chat_client.ASLEEP


def test_the_page_timeout_can_be_changed():
    # The VS Code config raises it, so a breakpoint in the API doesn't make the page give up.
    assert make_client("http://127.0.0.1:8000", timeout=3600).timeout.read == 3600


@pytest.mark.parametrize("conversation_id", ["..", "../approvals", "a/../../docs", "abc?x=1", ""])
def test_a_crafted_conversation_id_never_reaches_the_api(conversation_id):
    def handler(request):
        raise AssertionError(f"Requested {request.url}")

    client = httpx.Client(base_url="http://api", transport=httpx.MockTransport(handler))
    with pytest.raises(ChatClientError) as e:
        fetch_conversation(client, 1, conversation_id)
    assert e.value.conversation_lost
