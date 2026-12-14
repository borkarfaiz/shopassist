"""Test the agent loop (through AnthropicAgent) with a FAKE Claude client: no API key, no cost, deterministic.

Testing agent control flow separately from model quality is a common interview topic.
Model quality is covered by evals on day 4.
"""

from types import SimpleNamespace as NS

import pytest

from shopassist.agents import base
from shopassist.agents.anthropic_agent import AnthropicAgent
from shopassist.agents.base import MAX_TURNS


def text_block(text):
    return NS(type="text", text=text)


def tool_block(id_, name, input_):
    return NS(type="tool_use", id=id_, name=name, input=input_)


def response(content, stop_reason):
    return NS(content=content, stop_reason=stop_reason, usage=NS(input_tokens=100, output_tokens=20))


class FakeClient:
    """Returns scripted responses in order and records every request."""

    def __init__(self, responses):
        self._responses = list(responses)
        self.requests = []
        self.beta = NS(messages=NS(create=self._create))

    def _create(self, **kwargs):
        # Snapshot the messages, because the agent keeps mutating the same list
        self.requests.append({**kwargs, "messages": list(kwargs["messages"])})
        return self._responses.pop(0)


@pytest.fixture
def fake_tools(monkeypatch):
    calls = []

    def fake_execute(name, tool_input, customer_id):
        calls.append((name, tool_input, customer_id))
        return '{"status": "shipped"}', False

    monkeypatch.setattr(base, "execute_tool", fake_execute)
    return calls


def test_tool_call_then_answer(fake_tools):
    client = FakeClient(
        [
            response([tool_block("t1", "get_order", {"order_id": 1042})], "tool_use"),
            response([text_block("Your order #1042 has shipped.")], "end_turn"),
        ]
    )
    agent = AnthropicAgent(customer_id=7, client=client)

    result = agent.chat("Where is my order 1042?")

    assert result.text == "Your order #1042 has shipped."
    assert result.usage.api_calls == 2
    # customer_id comes from the session (7), not from the model's input
    assert fake_tools == [("get_order", {"order_id": 1042}, 7)]
    # The 2nd request must include the tool_result with the matching tool_use_id
    last_msg = client.requests[1]["messages"][-1]
    assert last_msg["role"] == "user"
    assert last_msg["content"][0]["tool_use_id"] == "t1"


def test_parallel_tool_results_sent_in_one_message(fake_tools):
    client = FakeClient(
        [
            response(
                [
                    tool_block("a", "get_order", {"order_id": 1}),
                    tool_block("b", "get_order", {"order_id": 2}),
                ],
                "tool_use",
            ),
            response([text_block("done")], "end_turn"),
        ]
    )
    AnthropicAgent(customer_id=1, client=client).chat("compare orders 1 and 2")

    results_msg = client.requests[1]["messages"][-1]
    assert [r["tool_use_id"] for r in results_msg["content"]] == ["a", "b"]


def test_loop_is_bounded(fake_tools):
    looping = [response([tool_block(f"t{i}", "get_order", {"order_id": 1})], "tool_use") for i in range(MAX_TURNS)]
    result = AnthropicAgent(customer_id=1, client=FakeClient(looping)).chat("hi")

    assert "human agent" in result.text
    assert result.usage.api_calls == MAX_TURNS


def test_memory_across_turns(fake_tools):
    client = FakeClient(
        [
            response([text_block("Hi Aarav!")], "end_turn"),
            response([text_block("You said your name is Aarav.")], "end_turn"),
        ]
    )
    agent = AnthropicAgent(customer_id=1, client=client)
    agent.chat("I'm Aarav")
    agent.chat("What's my name?")

    # The second request carries the whole history: user, assistant, user
    assert [m["role"] for m in client.requests[1]["messages"]] == ["user", "assistant", "user"]
