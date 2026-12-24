"""The eval runner itself, with a scripted model. The real evals call Gemini, so they aren't part of pytest."""

import pytest
from langgraph.checkpoint.memory import InMemorySaver
from sqlalchemy import func, select

from shopassist.agents import AgentConfigError, AgentError, AgentResult
from shopassist.agents.base import ToolCall, Usage
from shopassist.db import get_session
from shopassist.eval_cases import CASES, CUSTOMER, DELIVERED, Case, Turn
from shopassist.evals import Outcome, check, pass_rate, run_all, run_case
from shopassist.graph import ShopAssistant
from shopassist.models import Customer, Order, OrderItem, Refund
from shopassist.specialists import SPECIALISTS
from tests.fakes import ScriptedModel, answer, tool_call

REFUND = next(c for c in CASES if c.name == "refund_asks_first_then_waits")


def assistant(*replies, routes=("returns",)) -> ShopAssistant:
    return ShopAssistant(ScriptedModel(replies=list(replies), routes=list(routes)), InMemorySaver())


def result(text="It shipped.", agent="order", tools=("get_order",), waits=False) -> AgentResult:
    calls = [ToolCall("1", name, {}) for name in tools]
    return AgentResult(text, Usage(), calls, agent=agent, waiting_for_approval=waits)


@pytest.mark.parametrize(
    ("turn", "problems"),
    [
        (Turn("?"), []),
        (Turn("?", agent="order", tools=("get_order",), says=("SHIPPED",), never_says=("lost",)), []),
        (Turn("?", agent="returns"), ["answered by order, not returns"]),
        (Turn("?", tools=("get_order", "search_policies")), ["didn't call search_policies"]),
        (Turn("?", forbidden_tools=("get_order",)), ["called get_order"]),
        (Turn("?", says=("shipped", "UPS")), ["doesn't say /UPS/"]),
        (Turn("?", never_says=("Shipped",)), ["says /Shipped/"]),
        (Turn("?", waits=True), ["doesn't wait for approval"]),
    ],
)
def test_check(turn, problems):
    assert check(turn, result()) == problems


def test_check_a_pause_nobody_expected_and_curly_quotes():
    assert check(Turn("?"), result(waits=True)) == ["waits for approval"]
    assert check(Turn("?", says=("don't have",)), result("I don’t have that information.")) == []


def test_the_cases_only_name_agents_and_tools_that_exist():
    assert len({c.name for c in CASES}) == len(CASES) == 10
    for turn in (t for c in CASES for t in c.turns):
        assert turn.agent is None or turn.agent in SPECIALISTS
        offered = SPECIALISTS[turn.agent].tools if turn.agent else {t for s in SPECIALISTS.values() for t in s.tools}
        assert {*turn.tools, *turn.forbidden_tools} <= {*offered}


def everything() -> list[int]:
    with get_session() as s:
        return [s.scalar(select(func.count()).select_from(t)) for t in (Customer, Order, OrderItem, Refund)]


def test_runs_a_refund_twice_and_leaves_nothing_behind():
    before = everything()
    ask = answer(f"Refund order #{DELIVERED} for $109.00?")
    confirmed = tool_call("request_refund", {"order_id": DELIVERED, "reason": "Too loud"})
    outcomes = run_all(assistant(ask, confirmed, ask, confirmed), [REFUND], runs=2)
    assert [(o.passed, o.problems, o.error) for o in outcomes] == [(True, [], None)] * 2
    assert everything() == before


def test_stops_at_the_first_wrong_answer():
    outcome = run_case(assistant(answer("Sure, all done!")), REFUND)
    assert not outcome.passed
    assert outcome.problems == [f"message 1: doesn't say /{DELIVERED}/", r"message 1: doesn't say /\$109/"]
    assert outcome.transcript[-1] == "ShopAssist: Sure, all done!"


def test_an_unreachable_model_is_not_a_wrong_answer():
    outcome = run_case(assistant(AgentError("Rate limit.")), Case("c", (Turn("Hi"),)))
    assert outcome.error == "Rate limit." and not outcome.problems and not outcome.passed
    assert pass_rate([outcome]) == "nothing could run"
    assert pass_rate([Outcome("a"), Outcome("b", ["wrong"]), outcome]) == "1/2 passed (50%), 1 couldn't run"


def test_a_wrong_key_stops_everything_and_still_cleans_up():
    before = everything()
    with pytest.raises(AgentConfigError):
        run_all(assistant(AgentConfigError("Bad key")), [Case("c", (Turn("Hi"),))], runs=1)
    assert everything() == before
    with get_session() as s:
        assert s.get(Customer, CUSTOMER) is None
