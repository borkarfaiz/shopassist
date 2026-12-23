"""Refunds that wait for a person: the graph pauses, the decision is saved, and the conversation continues."""

import json
import uuid

import pytest
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.checkpoint.memory import InMemorySaver
from sqlalchemy import select

from shopassist.agents import AgentError
from shopassist.api import app, get_assistant
from shopassist.db import get_session
from shopassist.graph import (
    WAITING,
    ConversationNotFound,
    NotWaitingForDecision,
    ShopAssistant,
    WaitingForApproval,
    postgres_checkpointer,
)
from shopassist.models import Refund
from shopassist.refunds import decide_refund, request_refund
from shopassist.tools import TOOLS
from tests.fakes import ORDER_ID, ScriptedModel, answer, make_order, tool_call

pytestmark = pytest.mark.usefixtures("clean_db")

ASK = tool_call("request_refund", {"order_id": ORDER_ID, "reason": "Too small"}, call_id="refund-1")
WAITING_TEXT = WAITING.format(order_id=ORDER_ID, amount="$109.00")


def make(*replies, routes=("returns",), checkpointer=None) -> tuple[ShopAssistant, ScriptedModel]:
    model = ScriptedModel(replies=list(replies), routes=list(routes))
    return ShopAssistant(model, checkpointer or InMemorySaver()), model


def new_id() -> str:
    return uuid.uuid4().hex


def saved_refunds() -> list[Refund]:
    with get_session() as s:
        return list(s.scalars(select(Refund)))


def history(assistant, conversation_id) -> list:
    return assistant.graph.get_state(assistant._config(conversation_id)).values["messages"]


def test_the_conversation_pauses_until_a_decision():
    make_order()
    assistant, model = make(ASK)
    conversation_id = new_id()
    result = assistant.chat(conversation_id, 1, "Yes, refund it")

    assert result.waiting_for_approval
    assert result.text == WAITING_TEXT
    assert [c.name for c in result.tool_calls] == ["request_refund"]
    assert len(model.seen) == 1  # the model isn't called again until there is a decision
    [refund] = saved_refunds()
    assert (refund.status, refund.conversation_id) == ("pending", conversation_id)


@pytest.mark.parametrize(("approved", "decision"), [(True, "approved"), (False, "rejected")])
def test_continues_in_another_process_after_the_decision(approved, decision):
    make_order()
    conversation_id = new_id()
    first, _ = make(ASK, checkpointer=postgres_checkpointer())
    first.chat(conversation_id, 1, "Yes, refund it")
    [refund] = saved_refunds()
    decide_refund(refund.id, approved)

    # A new assistant with a new connection: like the API restarting while the customer waits.
    second, model = make(answer("Here is the outcome."), answer("Bye!"), checkpointer=postgres_checkpointer())
    try:
        result = second.continue_after_decision(conversation_id)

        assert result.text == "Here is the outcome." and not result.waiting_for_approval
        assert result.usage.api_calls == 1  # no supervisor: the same specialist goes on
        told = model.seen[0][-1]
        assert isinstance(told, ToolMessage) and told.tool_call_id == "refund-1"
        assert json.loads(told.content)["decision"] == decision
        assert len(saved_refunds()) == 1  # resuming didn't request it again

        assert second.chat(conversation_id, 1, "Thanks").text == "Bye!"  # and the chat is open again
        kinds = [type(m) for m in history(second, conversation_id)]
        assert kinds == [HumanMessage, AIMessage, ToolMessage, AIMessage, HumanMessage, AIMessage]
    finally:
        second.forget(conversation_id)


def test_a_message_while_waiting_is_refused_and_keeps_the_pause():
    make_order()
    assistant, _ = make(ASK, answer("Approved!"))
    conversation_id = new_id()
    assistant.chat(conversation_id, 1, "Yes, refund it")

    with pytest.raises(WaitingForApproval, match=f"#{ORDER_ID}"):
        assistant.chat(conversation_id, 1, "Hello?")
    with pytest.raises(ConversationNotFound):  # someone else isn't even told that it is waiting
        assistant.chat(conversation_id, 2, "Hello?")

    decide_refund(saved_refunds()[0].id, approved=True)
    assert assistant.continue_after_decision(conversation_id).text == "Approved!"


def test_continuing_needs_a_paused_conversation_and_a_decision():
    make_order()
    assistant, _ = make(ASK, answer("Approved!"))
    conversation_id = new_id()
    with pytest.raises(NotWaitingForDecision):
        assistant.continue_after_decision(conversation_id)  # no such conversation

    assistant.chat(conversation_id, 1, "Yes, refund it")
    with pytest.raises(NotWaitingForDecision, match="hasn't been decided"):
        assistant.continue_after_decision(conversation_id)

    decide_refund(saved_refunds()[0].id, approved=True)
    assistant.continue_after_decision(conversation_id)
    with pytest.raises(NotWaitingForDecision):
        assistant.continue_after_decision(conversation_id)  # a second click on "approve"


@pytest.mark.parametrize(
    ("args", "error"),
    [
        ({"order_id": 1042, "reason": "Too slow"}, "only delivered orders"),
        ({"order_id": 1050, "reason": "Too small"}, "No order #1050"),  # customer 2's order
        ({"order_id": ORDER_ID, "reason": ""}, "Invalid input"),
    ],
)
def test_a_refused_request_goes_back_to_the_model_without_a_pause(args, error):
    make_order()
    assistant, model = make(tool_call("request_refund", args), answer("Sorry, no."))
    result = assistant.chat(new_id(), 1, "Refund it")

    assert result.text == "Sorry, no." and not result.waiting_for_approval
    assert model.seen[1][-1].status == "error" and error in model.seen[1][-1].content
    assert saved_refunds() == []


def test_only_the_returns_agent_can_request_a_refund():
    make_order()
    assistant, model = make(ASK, answer("I can't."), routes=["order"])
    assert not assistant.chat(new_id(), 1, "Refund it").waiting_for_approval
    assert "You can only use" in model.seen[1][-1].content
    assert saved_refunds() == []


def test_the_day_1_agents_are_not_offered_refunds():
    # They send all of TOOLS to the model and can't pause.
    assert "request_refund" not in [t["name"] for t in TOOLS]


def test_every_tool_call_in_the_same_reply_gets_one_result():
    make_order()
    calls = [
        {"name": "request_refund", "args": {"order_id": ORDER_ID, "reason": "Too small"}, "id": "a"},
        {"name": "request_refund", "args": {"order_id": 1043, "reason": "Too small"}, "id": "b"},
        {"name": "get_order", "args": {"order_id": 1042}, "id": "c"},
    ]
    assistant, model = make(AIMessage(content="", tool_calls=calls), answer("One approved."))
    conversation_id = new_id()
    assistant.chat(conversation_id, 1, "Refund both")
    [refund] = saved_refunds()
    assert refund.order_id == ORDER_ID
    decide_refund(refund.id, approved=True)
    assistant.continue_after_decision(conversation_id)

    results = {m.tool_call_id: m for m in model.seen[1] if isinstance(m, ToolMessage)}
    assert len([m for m in model.seen[1] if isinstance(m, ToolMessage)]) == 3
    assert "approved" in results["a"].content
    assert "One refund at a time" in results["b"].content
    assert results["c"].status == "success"


def test_the_customer_still_hears_the_decision_if_the_model_fails():
    make_order()
    assistant, model = make(ASK, RuntimeError("rate limit"), answer("You're welcome."))
    conversation_id = new_id()
    assistant.chat(conversation_id, 1, "Yes, refund it")
    decide_refund(saved_refunds()[0].id, approved=True)

    result = assistant.continue_after_decision(conversation_id)
    assert "approved the refund" in result.text and str(ORDER_ID) in result.text
    assert result.usage.api_calls == 0
    assistant.chat(conversation_id, 1, "Thanks")
    assert result.text in [m.content for m in model.seen[-1]]  # kept in the conversation


def test_a_crash_after_saving_the_request_but_before_the_pause():
    make_order()
    assistant, _ = make(answer("Approved!"))
    conversation_id = new_id()
    saved = request_refund(ORDER_ID, 1, "Too small", conversation_id)
    # What the checkpointer has at that moment: the tools node finished, the approval node never started.
    waiting = {"refund_id": saved.id, "order_id": ORDER_ID, "amount": "$109.00", "tool_call_id": "refund-1"}
    state = {"messages": [HumanMessage("Yes"), ASK], "customer_id": 1, "specialist": "returns", "refund": waiting}
    assistant.graph.update_state(assistant._config(conversation_id), state, as_node="tools")

    with pytest.raises(WaitingForApproval):
        assistant.chat(conversation_id, 1, "Hello?")
    decide_refund(saved.id, approved=True)
    assert assistant.continue_after_decision(conversation_id).text == "Approved!"


def test_an_error_after_the_request_is_saved_keeps_the_pause():
    make_order()
    assistant, _ = make(ASK, answer("Approved!"))
    conversation_id = new_id()

    def broken(_):
        raise AgentError("lost")

    with pytest.raises(AgentError, match="lost"):
        assistant.chat(conversation_id, 1, "Yes", on_token=broken)  # only the waiting text is streamed
    decide_refund(saved_refunds()[0].id, approved=True)
    assert assistant.continue_after_decision(conversation_id).text == "Approved!"


def test_the_waiting_text_is_streamed_too():
    make_order()
    assistant, _ = make(ASK)
    tokens = []
    result = assistant.chat(new_id(), 1, "Yes", on_token=tokens.append)
    assert "".join(tokens) == result.text == WAITING_TEXT


def test_api_says_it_is_waiting_and_refuses_the_next_message_with_409():
    make_order()
    assistant, _ = make(ASK)
    app.dependency_overrides[get_assistant] = lambda: assistant
    try:
        client = TestClient(app, headers={"X-Customer-Id": "1"})
        body = client.post("/chat", json={"message": "Yes, refund it"}).json()
        assert body["waiting_for_approval"] is True and body["reply"] == WAITING_TEXT

        again = {"message": "Hello?", "conversation_id": body["conversation_id"]}
        r = client.post("/chat", json=again)
        assert r.status_code == 409 and r.json()["detail"] == WAITING_TEXT
        stream = client.post("/chat/stream", json=again).text
        assert '"status": 409' in stream and '"conversation_lost": false' in stream
    finally:
        app.dependency_overrides.clear()
