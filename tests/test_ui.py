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

    `url`: the query parameters it is opened with. `page.sent`: the conversation id each message was sent with.
    """

    def offline(client, customer_id, conversation_id):
        raise ChatClientError("Can't reach the API")

    monkeypatch.setattr(chat_client, "fetch_conversation", offline)  # tests that need it replace it
    monkeypatch.setattr(chat_client, "wake_api", lambda api_url, give_up_after: None)
    monkeypatch.setattr(chat_client, "api_awake", lambda client: True)

    def open_page(*events, url: dict[str, str] | None = None) -> AppTest:
        def stream(client, customer_id, message, conversation_id=None):
            open_page.sent.append(conversation_id)
            for event in events:
                if isinstance(event, Exception):
                    raise event
                yield event

        monkeypatch.setattr(chat_client, "stream_message", stream)
        at = AppTest.from_file(UI, default_timeout=10)
        for name, value in (url or {}).items():
            at.query_params[name] = value
        return at.run()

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


def test_a_sleeping_api_is_woken_before_the_message_is_sent(page, monkeypatch):
    happened = []
    monkeypatch.setattr(chat_client, "api_awake", lambda client: False)
    monkeypatch.setattr(chat_client, "wait_until_awake", lambda client, give_up_after: happened.append(page.sent[:]))
    at = page(("conversation", "abc"), ("done", ChatReply("abc", "Hi!", [], 10, 5)))
    at.chat_input[0].set_value("hello").run()
    assert not at.exception
    assert happened == [[]] and page.sent == [None]  # waited while nothing was sent, then sent it once
    assert shown(at) == ["hello", "Hi!"]


def test_an_api_that_stays_asleep_gives_a_clear_error_and_keeps_the_page_usable(page, monkeypatch):
    def stays_asleep(client, give_up_after):
        raise ChatClientError("The demo server didn't wake up.")

    monkeypatch.setattr(chat_client, "api_awake", lambda client: False)
    monkeypatch.setattr(chat_client, "wait_until_awake", stays_asleep)
    at = page()
    at.chat_input[0].set_value("hello").run()
    assert not at.exception
    assert [e.value for e in at.error] == ["The demo server didn't wake up."]
    assert page.sent == [] and not at.chat_input[0].disabled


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


def test_shows_the_first_of_two_decisions_while_the_second_waits(page, api):
    yes, first = {"role": "user", "text": "Both"}, {"role": "assistant", "text": "First approved."}
    api.saved = Conversation("waiting_for_approval", [yes])
    reply = ChatReply("abc", "Waiting for approval.", [], 10, 5, waiting_for_approval=True)
    at = page(("conversation", "abc"), ("done", reply))
    at.chat_input[0].set_value("Both").run()

    api.saved = Conversation("waiting_for_approval", [yes, first])
    at.run()
    at.run()  # and only once
    assert not at.exception
    assert shown(at) == ["Both", "Waiting for approval.", "First approved."]
    assert at.chat_input[0].disabled

    api.saved = Conversation("ready", [yes, first, {"role": "assistant", "text": "Second rejected."}])
    at.run()
    assert shown(at) == ["Both", "Waiting for approval.", "First approved.", "Second rejected."]
    assert not at.chat_input[0].disabled


@pytest.mark.parametrize("status", ["waiting_for_approval", "answering"])
def test_a_lost_reply_still_leads_to_the_refund_decision(page, api, status):
    api.saved = Conversation(status, [{"role": "user", "text": "Yes"}])
    at = page(("conversation", "abc"), ChatClientError("Took too long."))
    at.chat_input[0].set_value("Yes").run()
    api.saved = Conversation("waiting_for_approval", [{"role": "user", "text": "Yes"}])
    at.run()
    assert not at.exception
    assert shown(at) == ["Yes"] and at.chat_input[0].disabled and "refund" in at.info[0].value

    api.saved = Conversation("ready", [{"role": "user", "text": "Yes"}, {"role": "assistant", "text": "Approved!"}])
    at.run()
    assert shown(at) == ["Yes", "Approved!"] and not at.chat_input[0].disabled


# ---------------------------------------------------------------- after a refresh: a new session, the same URL
@pytest.fixture
def api(monkeypatch):
    """The conversation the API has saved: set `api.saved` (an exception is raised). `api.asked` holds the calls."""

    class Api:
        saved: Conversation | ChatClientError
        asked: list[tuple[int, str]]

    def fetch(client, customer_id, conversation_id):
        Api.asked.append((customer_id, conversation_id))
        if isinstance(Api.saved, Exception):
            raise Api.saved
        return Api.saved

    Api.asked = []
    monkeypatch.setattr(chat_client, "fetch_conversation", fetch)
    return Api


QUESTION = {"role": "user", "text": "Where is #1042?"}
ANSWER = {"role": "assistant", "text": "It shipped."}


def test_the_url_holds_the_conversation_until_a_new_one_starts(page):
    at = page(("conversation", "abc"), ChatClientError("Took too long."))
    assert "conversation" not in at.query_params
    at.chat_input[0].set_value("hello").run()
    assert at.query_params["conversation"] == "abc"  # already there, although the answer never came

    at.button[0].click().run()  # New conversation
    assert "conversation" not in at.query_params

    at.chat_input[0].set_value("hello").run()
    at.selectbox[0].set_value(2).run()  # another customer
    assert "conversation" not in at.query_params


def test_a_refresh_brings_the_conversation_back(page, api):
    api.saved = Conversation("ready", [QUESTION, ANSWER])
    done = ("done", ChatReply("abc", "Tomorrow.", [], 10, 5))
    at = page(("conversation", "abc"), done, url={"customer": "Priya Nair", "conversation": "abc"})
    assert not at.exception
    assert shown(at) == ["Where is #1042?", "It shipped."]
    assert not at.chat_input[0].disabled and not at.info

    at.chat_input[0].set_value("When does it arrive?").run()
    assert shown(at) == ["Where is #1042?", "It shipped.", "When does it arrive?", "Tomorrow."]
    assert page.sent == ["abc"]
    assert api.asked == [(2, "abc")]  # as customer 2, and only once


def test_a_refresh_while_a_refund_waits_still_shows_the_outcome(page, api):
    api.saved = Conversation("waiting_for_approval", [{"role": "user", "text": "Yes"}])
    at = page(url={"conversation": "abc"})
    assert at.chat_input[0].disabled and "refund" in at.info[0].value

    api.saved = Conversation("ready", [{"role": "user", "text": "Yes"}, {"role": "assistant", "text": "Approved!"}])
    at.run()
    assert not at.exception
    assert shown(at) == ["Yes", "Approved!"]
    assert not at.chat_input[0].disabled and not at.info


def test_a_refresh_halfway_through_an_answer(page, api):
    api.saved = Conversation("answering", [QUESTION])
    at = page(("conversation", "abc"), ChatClientError("Still answering."), url={"conversation": "abc"})
    assert shown(at) == ["Where is #1042?"]
    assert "Still working" in at.info[0].value
    assert not at.chat_input[0].disabled  # after a crash of the API, only a new message helps

    at.chat_input[0].set_value("hello?").run()  # too early: refused, and the page keeps waiting
    assert [e.value for e in at.error] == ["Still answering."] and at.info

    api.saved = Conversation("ready", [QUESTION, ANSWER])
    at.run()
    assert not at.exception
    assert shown(at) == ["Where is #1042?", "It shipped."] and not at.info


def test_a_refresh_halfway_through_an_answer_that_asks_for_a_refund(page, api):
    api.saved = Conversation("answering", [{"role": "user", "text": "Yes"}])
    at = page(url={"conversation": "abc"})
    api.saved = Conversation("waiting_for_approval", [{"role": "user", "text": "Yes"}])
    at.run()
    assert not at.exception
    assert at.chat_input[0].disabled and "refund" in at.info[0].value


def test_a_conversation_in_the_url_that_does_not_exist_or_is_someone_elses(page, api):
    api.saved = ChatClientError("This conversation no longer exists.", conversation_lost=True)
    at = page(url={"conversation": "abc"})
    assert not at.exception
    assert [w.value for w in at.warning] == ["This conversation no longer exists."]
    assert "conversation" not in at.query_params and not at.chat_input[0].disabled


def test_a_refresh_while_the_api_is_down_can_be_tried_again(page, api):
    api.saved = ChatClientError("Can't reach the API")
    at = page(url={"conversation": "abc"})
    assert not at.exception
    assert [e.value for e in at.error] == ["Can't reach the API"] and not at.chat_input
    assert at.query_params["conversation"] == "abc"

    api.saved = Conversation("ready", [QUESTION, ANSWER])
    next(b for b in at.button if b.label == "Try again").click().run()
    assert shown(at) == ["Where is #1042?", "It shipped."] and not at.error
