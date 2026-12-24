"""Tests for the chat page. Streamlit's AppTest runs ui.py without a browser; a fake stream replaces the API."""

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from shopassist import chat_client
from shopassist.chat_client import ChatClientError, ChatReply, Conversation

UI = Path(chat_client.__file__).with_name("ui.py")


@pytest.fixture
def page(monkeypatch):
    """page(*events) opens the page; sending a message then gives these events (an exception is raised).

    `page.sent` holds the conversation id each message was sent with.
    """

    def open_page(*events) -> AppTest:
        def stream(client, customer_id, message, conversation_id=None):
            open_page.sent.append(conversation_id)
            for event in events:
                if isinstance(event, Exception):
                    raise event
                yield event

        monkeypatch.setattr(chat_client, "stream_message", stream)
        return AppTest.from_file(UI, default_timeout=10).run()

    open_page.sent = []
    return open_page


def shown(at: AppTest) -> list[str]:
    """The text in the chat, one entry per message."""
    return [m.markdown[0].value for m in at.chat_message if m.markdown]


def test_shows_the_final_answer_and_continues_the_conversation(page):
    reply = ChatReply("abc", "It shipped.", [{"name": "get_order", "input": {"order_id": 1042}}], 23, 11)
    at = page(("conversation", "abc"), ("token", "Let me check."), ("token", "\n\nIt shipped."), ("done", reply))
    at.chat_input[0].set_value("Where is #1042?").run()
    assert not at.exception
    assert shown(at) == ["Where is #1042?", "It shipped."]  # without "Let me check."

    at.chat_input[0].set_value("And #1043?").run()
    assert page.sent == [None, "abc"]


def test_after_a_timeout_the_next_message_continues_the_same_conversation(page):
    at = page(("conversation", "abc"), ("token", "It shi"), ChatClientError("Took too long."))
    at.chat_input[0].set_value("Where is #1042?").run()
    assert not at.exception
    assert [e.value for e in at.error] == ["Took too long."]
    assert "It shi" not in shown(at)  # no half answer left behind

    at.chat_input[0].set_value("Where is #1042?").run()
    assert page.sent == [None, "abc"]


def test_a_lost_conversation_starts_over(page):
    at = page(("conversation", "abc"), ChatClientError("Rate limit.", conversation_lost=True))
    at.chat_input[0].set_value("hello").run()
    at.chat_input[0].set_value("hello").run()
    assert page.sent == [None, None]


def test_waits_for_a_refund_decision_then_shows_the_answer(page, monkeypatch):
    saved = Conversation("waiting_for_approval", [{"role": "user", "text": "Yes"}])
    asked = []

    def fetch(client, customer_id, conversation_id):
        asked.append((customer_id, conversation_id))
        if isinstance(saved, Exception):
            raise saved
        return saved

    monkeypatch.setattr(chat_client, "fetch_conversation", fetch)
    reply = ChatReply("abc", "Waiting for approval.", [], 10, 5, waiting_for_approval=True)
    at = page(("conversation", "abc"), ("token", "Waiting for approval."), ("done", reply))
    at.chat_input[0].set_value("Yes").run()
    assert not at.exception
    assert shown(at) == ["Yes", "Waiting for approval."]
    assert at.chat_input[0].disabled and len(at.info) == 1
    assert asked == [(1, "abc")]

    # Still waiting while the API is down, and while the model is writing. (A run stands in for the 5-second timer.)
    saved = ChatClientError("Can't reach the API")
    assert at.run().chat_input[0].disabled
    saved = Conversation("answering", [])
    assert at.run().chat_input[0].disabled

    saved = Conversation("ready", [{"role": "user", "text": "Yes"}, {"role": "assistant", "text": "Approved!"}])
    at.run()
    assert not at.exception
    assert shown(at) == ["Yes", "Waiting for approval.", "Approved!"]
    assert not at.chat_input[0].disabled and not at.info
