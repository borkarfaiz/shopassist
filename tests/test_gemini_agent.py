"""Test GeminiAgent with a fake client: no API key, no network."""

from types import SimpleNamespace as NS

import pytest
from google.genai import errors, types

from shopassist.agents import AgentError, base
from shopassist.agents.gemini_agent import GeminiAgent


def response(*parts):
    content = types.Content(role="model", parts=list(parts))
    return NS(candidates=[NS(content=content, finish_reason=types.FinishReason.STOP)], usage_metadata=None)


def call(id_, name, args):
    return types.Part(function_call=types.FunctionCall(id=id_, name=name, args=args))


class FakeClient:
    def __init__(self, responses):
        self._responses = list(responses)
        self.requests = []
        self.models = NS(generate_content=self._generate)

    def _generate(self, **kwargs):
        self.requests.append(list(kwargs["contents"]))
        next_response = self._responses.pop(0)
        if isinstance(next_response, Exception):
            raise next_response
        return next_response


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
        [response(call("c1", "get_order", {"order_id": 1042})), response(types.Part(text="It has shipped."))]
    )

    result = GeminiAgent(customer_id=7, client=client).chat("Where is order 1042?")

    assert result.text == "It has shipped."
    assert fake_tools == [("get_order", {"order_id": 1042}, 7)]  # customer id from the session
    reply = client.requests[1][-1].parts[0].function_response
    assert (reply.id, reply.name, reply.response) == ("c1", "get_order", {"status": "shipped"})


def test_failed_request_is_removed_from_history(fake_tools):
    client = FakeClient([response(call("c1", "get_order", {"order_id": 1})), errors.APIError(429, {})])
    agent = GeminiAgent(customer_id=1, client=client)

    with pytest.raises(AgentError, match="limit reached"):
        agent.chat("hi")

    assert agent.history == []
