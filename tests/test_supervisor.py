"""Tests for the supervisor and the three specialists (graph.py + specialists.py), with a scripted fake model."""

import json
import uuid

import pytest
from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from langgraph.checkpoint.memory import InMemorySaver

from shopassist.agents import AgentError
from shopassist.graph import ShopAssistant
from shopassist.specialists import SPECIALISTS, parse_route
from shopassist.tools import REFUND_TOOL, TOOLS
from tests.fakes import ScriptedModel, answer, tool_call


def make(*replies, routes=("product",)) -> tuple[ShopAssistant, ScriptedModel]:
    model = ScriptedModel(replies=list(replies), routes=list(routes))
    return ShopAssistant(model, InMemorySaver()), model


def new_id() -> str:
    return uuid.uuid4().hex


@pytest.mark.parametrize(
    ("name", "tools"),
    [
        ("product", {"search_products", "search_policies"}),
        ("order", {"get_order", "list_my_orders", "search_policies"}),
        ("returns", {"get_order", "list_my_orders", "search_policies", "request_refund"}),
    ],
)
def test_the_chosen_specialist_answers_with_its_own_prompt_and_tools(name, tools):
    assistant, model = make(answer("done"), routes=[name])
    result = assistant.chat(new_id(), customer_id=1, text="hi")

    assert result.agent == name
    assert model.seen[0][0].content == SPECIALISTS[name].prompt
    assert set(model.tools_offered[0]) == tools


def test_every_tool_belongs_to_a_specialist():
    used = {tool for s in SPECIALISTS.values() for tool in s.tools}
    assert used == {t["name"] for t in [*TOOLS, REFUND_TOOL]}


def test_after_a_tool_the_same_specialist_continues():
    assistant, model = make(tool_call("get_order", {"order_id": 1042}), answer("It shipped."), routes=["order"])
    assistant.chat(new_id(), customer_id=1, text="Where is order 1042?")

    assert [seen[0].content for seen in model.seen] == [SPECIALISTS["order"].prompt] * 2
    assert len(model.routing_seen) == 1  # routed once per message, not once per step


def test_each_message_is_routed_again_and_history_is_shared():
    assistant, model = make(answer("It shipped."), answer("Try these."), routes=["order", "product"])
    conversation_id = new_id()
    first = assistant.chat(conversation_id, customer_id=1, text="Where is my order?")
    second = assistant.chat(conversation_id, customer_id=1, text="Any headphones?")

    assert (first.agent, second.agent) == ("order", "product")
    assert [m.content for m in model.seen[1][1:]] == ["Where is my order?", "It shipped.", "Any headphones?"]


def test_supervisor_reads_plain_text_without_tool_output():
    assistant, model = make(
        tool_call("get_order", {"order_id": 1042}), answer("It shipped."), answer("Yes."), routes=["order", "returns"]
    )
    conversation_id = new_id()
    assistant.chat(conversation_id, customer_id=1, text="Where is order 1042?")
    assistant.chat(conversation_id, customer_id=1, text="Can I send it back?")

    sent = model.routing_seen[1]
    assert [type(m) for m in sent] == [SystemMessage, HumanMessage]
    for text in ("Where is order 1042?", "It shipped.", "Can I send it back?"):
        assert text in sent[1].content
    assert "tracking" not in sent[1].content  # what get_order returned


def test_unclear_route_stays_with_the_last_specialist_or_product():
    assistant, _ = make(answer("a"), answer("b"), answer("c"), routes=["no idea", "returns", "no idea"])
    conversation_id = new_id()
    agents = [assistant.chat(conversation_id, customer_id=1, text="hm").agent for _ in range(3)]
    assert agents == ["product", "returns", "returns"]


@pytest.mark.parametrize(
    ("reply", "expected"),
    [
        ("order", "order"),
        (" Returns.\n", "returns"),
        ("**product**", "product"),
        ("order or returns", None),  # two choices is no choice
        ("reorder", None),
        ("", None),
    ],
)
def test_parse_route(reply, expected):
    assert parse_route(reply) == expected


def test_a_specialist_cannot_run_another_specialists_tool():
    # The shared history shows other specialists' tool calls, so a model may copy one it wasn't given.
    assistant, model = make(tool_call("get_order", {"order_id": 1042}), answer("Sorry."), routes=["product"])
    assistant.chat(new_id(), customer_id=1, text="Where is order 1042?")

    tool_message = model.seen[1][-1]
    assert isinstance(tool_message, ToolMessage) and tool_message.status == "error"
    assert "error" in json.loads(tool_message.content)
    assert "1042" not in tool_message.content


def test_failed_supervisor_call_drops_the_message():
    assistant, model = make(answer("first"), answer("retried"), routes=["order", RuntimeError("boom"), "order"])
    conversation_id = new_id()
    assistant.chat(conversation_id, customer_id=1, text="one")
    with pytest.raises(AgentError):
        assistant.chat(conversation_id, customer_id=1, text="two")
    assistant.chat(conversation_id, customer_id=1, text="two again")

    assert [m.content for m in model.seen[-1][1:]] == ["one", "first", "two again"]
