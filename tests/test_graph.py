"""Tests for the LangGraph agent. A scripted fake model replaces Gemini/Claude, so no API key is needed.

Most tests keep conversations in memory (InMemorySaver); one uses the real Postgres
checkpointer to show a conversation survives a restart. Orders come from the seed script
(order 1042 belongs to customer 1).
"""

import json
import logging
import uuid

import pytest
from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from langgraph.checkpoint.memory import InMemorySaver

from shopassist import graph
from shopassist.agents import AgentError
from shopassist.config import Settings
from shopassist.graph import GIVE_UP, MAX_TURNS, ConversationNotFound, ShopAssistant, postgres_checkpointer
from tests.fakes import ScriptedModel, answer, tool_call


def make(*replies, **kwargs) -> tuple[ShopAssistant, ScriptedModel]:
    model = ScriptedModel(replies=list(replies), **kwargs)
    return ShopAssistant(model, InMemorySaver()), model


def new_id() -> str:
    return uuid.uuid4().hex


def test_answers_without_tools():
    assistant, model = make(answer("Hello!"))
    result = assistant.chat(new_id(), customer_id=1, text="hi")

    assert result.text == "Hello!"
    assert result.tool_calls == []
    # The supervisor's call (3 in, 1 out) plus the specialist's (10 in, 5 out).
    assert (result.usage.api_calls, result.usage.input_tokens, result.usage.output_tokens) == (2, 13, 6)
    sent = model.seen[0]
    assert isinstance(sent[0], SystemMessage)  # the prompt is added on every call, not stored
    assert isinstance(sent[1], HumanMessage) and sent[1].content == "hi"


def test_runs_a_tool_then_answers():
    assistant, model = make(tool_call("get_order", {"order_id": 1042}), answer("It shipped."))
    result = assistant.chat(new_id(), customer_id=1, text="Where is order 1042?")

    assert result.text == "It shipped."
    assert [(c.name, c.input) for c in result.tool_calls] == [("get_order", {"order_id": 1042})]
    assert result.usage.api_calls == 3  # supervisor, tool request, answer
    tool_message = model.seen[1][-1]
    assert isinstance(tool_message, ToolMessage)
    assert json.loads(tool_message.content)["order_id"] == 1042


def test_tools_use_the_signed_in_customer_not_the_model():
    # Customer 2 asks for customer 1's order: the tool runs as customer 2 and finds nothing.
    assistant, model = make(tool_call("get_order", {"order_id": 1042}), answer("Not found."))
    assistant.chat(new_id(), customer_id=2, text="Where is order 1042?")

    tool_message = model.seen[1][-1]
    assert "error" in json.loads(tool_message.content)


def test_follow_up_sees_the_earlier_conversation():
    assistant, model = make(answer("first"), answer("second"))
    conversation_id = new_id()
    assistant.chat(conversation_id, customer_id=1, text="one")
    assistant.chat(conversation_id, customer_id=1, text="two")

    contents = [m.content for m in model.seen[1][1:]]
    assert contents == ["one", "first", "two"]


def test_owner_is_known_and_checked():
    assistant, _ = make(answer("hi"))
    conversation_id = new_id()
    assert assistant.owner(conversation_id) is None
    assistant.chat(conversation_id, customer_id=1, text="hello")
    assert assistant.owner(conversation_id) == 1

    with pytest.raises(ConversationNotFound):
        assistant.chat(conversation_id, customer_id=2, text="let me in")


def test_stops_after_max_turns():
    assistant, model = make(tool_call("list_my_orders", {}), repeat_last=True)
    result = assistant.chat(new_id(), customer_id=1, text="loop forever")

    assert len(model.seen) == MAX_TURNS
    assert "human agent" in result.text


def test_failed_model_call_drops_the_unfinished_turn():
    assistant, model = make(answer("first"), RuntimeError("boom"), answer("retried"))
    conversation_id = new_id()
    assistant.chat(conversation_id, customer_id=1, text="one")

    with pytest.raises(AgentError):
        assistant.chat(conversation_id, customer_id=1, text="two")
    result = assistant.chat(conversation_id, customer_id=1, text="two again")

    assert result.text == "retried"
    contents = [m.content for m in model.seen[-1][1:]]
    assert contents == ["one", "first", "two again"]  # the failed "two" is gone


def test_failed_first_message_leaves_no_conversation():
    assistant, _ = make(RuntimeError("boom"))
    conversation_id = new_id()
    with pytest.raises(AgentError):
        assistant.chat(conversation_id, customer_id=1, text="hi")
    assert assistant.owner(conversation_id) is None


def test_conversation_survives_a_restart_with_postgres():
    conversation_id = new_id()
    first = ShopAssistant(ScriptedModel(replies=[answer("first")]), postgres_checkpointer())
    first.chat(conversation_id, customer_id=1, text="one")

    # A new assistant with a new connection: like the API process restarting.
    model = ScriptedModel(replies=[answer("second")])
    second = ShopAssistant(model, postgres_checkpointer())
    try:
        second.chat(conversation_id, customer_id=1, text="two")
        assert [m.content for m in model.seen[0][1:]] == ["one", "first", "two"]
        assert second.owner(conversation_id) == 1
    finally:
        second.forget(conversation_id)
    assert second.owner(conversation_id) is None


def test_model_timeout_gives_a_clear_message():
    assistant, _ = make(TimeoutError("read timed out"))
    with pytest.raises(AgentError, match="took too long"):
        assistant.chat(new_id(), customer_id=1, text="hi")


def test_a_used_up_quota_gives_the_visitor_a_friendly_message():
    from langchain_google_genai.chat_models import GoogleRateLimitError  # slow to load, so only here

    assistant, _ = make(GoogleRateLimitError("429 RESOURCE_EXHAUSTED"))
    with pytest.raises(AgentError, match="Thank you for visiting"):
        assistant.chat(new_id(), 1, "hello")


@pytest.mark.parametrize("provider", ["gemini", "anthropic"])
def test_model_calls_have_a_time_limit(monkeypatch, provider):
    fake = Settings(llm_provider=provider, gemini_api_key="test", anthropic_api_key="test", model_timeout_seconds=12)
    monkeypatch.setattr(graph, "get_settings", lambda: fake)
    model = graph.build_chat_model()
    assert (model.timeout if provider == "gemini" else model.default_request_timeout) == 12


def test_turn_left_by_a_crash_is_cleaned_up_before_the_next_message():
    assistant, model = make(answer("first"), answer("second"))
    conversation_id = new_id()
    assistant.chat(conversation_id, customer_id=1, text="one")
    # What a process that died while running a tool leaves behind: a question and a tool call without a result.
    crashed = [HumanMessage("lost"), tool_call("list_my_orders", {})]
    assistant.graph.update_state(assistant._config(conversation_id), {"messages": crashed}, as_node="product")

    result = assistant.chat(conversation_id, customer_id=1, text="two")

    assert [m.content for m in model.seen[-1][1:]] == ["one", "first", "two"]
    assert result.usage.api_calls == 2


@pytest.mark.parametrize(("level", "visible"), [("DEBUG", True), ("INFO", False)])
def test_message_and_reply_are_logged_only_at_debug(caplog, level, visible):
    # Both can hold personal data, so normal (INFO) logs must not contain them.
    caplog.set_level(getattr(logging, level), logger="shopassist")
    assistant, _ = make(answer("It ships to 5 Elm Street."))
    assistant.chat(new_id(), customer_id=1, text="my address is 5 Elm Street")

    assert ("my address is" in caplog.text) == visible
    assert ("It ships to" in caplog.text) == visible


# ---------------------------------------------------------------- streaming
def test_tokens_are_only_the_specialists_text():
    assistant, _ = make(
        tool_call("get_order", {"order_id": 1042}, text="Let me check."), answer("It shipped yesterday.")
    )
    tokens = []
    result = assistant.chat(new_id(), 1, "Where is #1042?", on_token=tokens.append)
    # No supervisor reply ("order") and no tool result; a gap between two separate messages.
    assert tokens == ["Let ", "me ", "check.", "\n\n", "It ", "shipped ", "yesterday."]
    assert result.text == "It shipped yesterday."


def test_streaming_doesnt_repeat_earlier_answers_and_saves_the_same_history():
    assistant, _ = make(answer("one"), answer("two"))
    conversation_id = new_id()
    tokens = []
    assistant.chat(conversation_id, 1, "first")
    assistant.chat(conversation_id, 1, "second", on_token=tokens.append)
    assert tokens == ["two"]
    messages = assistant.graph.get_state(assistant._config(conversation_id)).values["messages"]
    assert [m.text for m in messages] == ["first", "one", "second", "two"]


def test_giving_up_is_streamed_too():
    assistant, _ = make(tool_call("list_my_orders", {}), repeat_last=True)
    tokens = []
    result = assistant.chat(new_id(), 1, "loop", on_token=tokens.append)
    assert "".join(tokens) == result.text == GIVE_UP
