"""Refunds that wait for a person: the graph pauses, the decision is saved, and the conversation continues."""

import json
import uuid

import pytest
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.checkpoint.memory import InMemorySaver
from sqlalchemy import select

from shopassist import graph
from shopassist.agents import AgentError
from shopassist.agents.base import MAX_TURNS
from shopassist.api import app, get_assistant
from shopassist.db import get_session
from shopassist.graph import (
    DECIDED,
    WAITING,
    ConversationNotFound,
    NotWaitingForDecision,
    ShopAssistant,
    WaitingForApproval,
    postgres_checkpointer,
)
from shopassist.locks import conversation_lock
from shopassist.models import Refund
from shopassist.refunds import decide_refund, request_refund
from shopassist.tools import TOOLS, execute_refund_request, execute_tool
from tests.fakes import ORDER_ID, ScriptedModel, answer, make_order, tool_call

pytestmark = pytest.mark.usefixtures("clean_db")

ASK = tool_call("request_refund", {"order_id": ORDER_ID, "reason": "Too small"}, call_id="refund-1")
WAITING_TEXT = WAITING.format(order_id=ORDER_ID, amount="$109.00")
APPROVED_TEXT = DECIDED["approved"].format(order_id=ORDER_ID, amount="$109.00")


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


class ProcessDied(BaseException):
    """Not an Exception, so none of our error handling runs: like the process being stopped."""


@pytest.mark.parametrize("next_step", ["the page asks", "staff try again", "the customer writes"])
def test_a_crash_after_the_decision_but_before_the_answer(next_step):
    make_order()
    assistant, _ = make(answer("Refund it?"), ASK, ProcessDied(), answer("Bye!"))
    conversation_id = new_id()
    assistant.chat(conversation_id, 1, "I want a refund")
    assistant.chat(conversation_id, 1, "Yes")
    decide_refund(saved_refunds()[0].id, approved=True)
    with pytest.raises(ProcessDied):
        assistant.continue_after_decision(conversation_id)

    if next_step == "the page asks":
        with conversation_lock(conversation_id):  # as if it were still being answered
            assert assistant.status(conversation_id) == "answering"
        assert assistant.status(conversation_id) == "ready"
    elif next_step == "staff try again":
        assert assistant.continue_after_decision(conversation_id).text == APPROVED_TEXT
        with pytest.raises(NotWaitingForDecision):
            assistant.continue_after_decision(conversation_id)  # told only once
    else:
        assert assistant.chat(conversation_id, 1, "Any news?").text == "Bye!"
    shown = [text for _, text in assistant.messages(conversation_id)]
    assert shown[:4] == ["I want a refund", "Refund it?", "Yes", APPROVED_TEXT]
    assert shown[4:] == (["Any news?", "Bye!"] if next_step == "the customer writes" else [])


@pytest.mark.parametrize("decided_first", [True, False])
def test_a_crash_between_saving_the_request_and_saving_the_step(monkeypatch, decided_first):
    make_order()
    calls = [
        {"name": "get_order", "args": {"order_id": ORDER_ID}, "id": "order"},
        {"name": "request_refund", "args": {"order_id": ORDER_ID, "reason": "Too small"}, "id": "refund-1"},
    ]
    assistant, model = make(AIMessage(content="", tool_calls=calls), answer("Approved!"))
    conversation_id = new_id()

    def save_then_die(*args):
        execute_refund_request(*args)
        raise ProcessDied

    monkeypatch.setattr(graph, "execute_refund_request", save_then_die)
    with pytest.raises(ProcessDied):
        assistant.chat(conversation_id, 1, "Yes, refund it")

    if not decided_first:
        with pytest.raises(WaitingForApproval):  # the pause is back, instead of dropping the request
            assistant.chat(conversation_id, 1, "Hello?")
    decide_refund(saved_refunds()[0].id, approved=True)
    assert assistant.continue_after_decision(conversation_id).text == "Approved!"
    results = [m.tool_call_id for m in model.seen[-1] if isinstance(m, ToolMessage)]
    assert sorted(results) == ["order", "refund-1"]  # every call has exactly one result
    assert [text for _, text in assistant.messages(conversation_id)] == ["Yes, refund it", "Approved!"]


def test_the_first_of_two_decisions_is_shown_while_the_second_waits():
    make_order()
    make_order(order_id=ORDER_ID + 1)
    second = tool_call("request_refund", {"order_id": ORDER_ID + 1, "reason": "Too small"}, call_id="refund-2")
    assistant, _ = make(ASK, second, answer("Both are decided."))
    conversation_id = new_id()
    assistant.chat(conversation_id, 1, "Refund both, yes")
    decide_refund(saved_refunds()[0].id, approved=True)

    assert assistant.continue_after_decision(conversation_id).waiting_for_approval
    asked = ("user", "Refund both, yes")
    assert assistant.messages(conversation_id) == [asked, ("assistant", APPROVED_TEXT)]

    decide_refund(saved_refunds()[1].id, approved=False)
    assistant.continue_after_decision(conversation_id)
    told = [("assistant", APPROVED_TEXT), ("assistant", "Both are decided.")]
    assert assistant.messages(conversation_id) == [asked, *told]


def test_the_turn_limit_does_not_hide_the_decision():
    make_order()
    lookups = [tool_call("get_order", {"order_id": ORDER_ID}, call_id=f"order-{i}") for i in range(MAX_TURNS - 1)]
    assistant, _ = make(*lookups, ASK)
    conversation_id = new_id()
    assert assistant.chat(conversation_id, 1, "Yes, refund it").waiting_for_approval
    decide_refund(saved_refunds()[0].id, approved=True)
    assert assistant.continue_after_decision(conversation_id).text == APPROVED_TEXT


def test_a_new_conversation_can_look_the_refund_up():
    make_order()

    def refund():
        return json.loads(execute_tool("get_order", {"order_id": ORDER_ID}, 1)[0])["refund"]

    assert refund() is None
    saved = request_refund(ORDER_ID, 1, "Too small", new_id())
    assert refund() == {"status": "pending", "amount": "$109.00"}
    decide_refund(saved.id, approved=False)
    assert refund()["status"] == "rejected"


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
