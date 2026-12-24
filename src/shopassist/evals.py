"""Evals: run the cases in eval_cases.py against the real model and print how many pass.

Unit tests replace the model with a script, so they check our code. Evals check what the model does with our
prompts and tools: the right agent, the right tools, and an answer with the right facts. Run them after changing
a prompt, a tool description or the model.

Run: uv run python -m shopassist.evals                       (about 35 model calls, 3 minutes on the free tier)
     uv run python -m shopassist.evals --runs 3              (each case 3 times: answers differ from run to run)
     uv run python -m shopassist.evals --case refund --show  (only names with "refund", and print the conversations)
"""

import argparse
import re
import uuid
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

from langchain_core.rate_limiters import InMemoryRateLimiter
from langgraph.checkpoint.memory import InMemorySaver
from rich.console import Console
from rich.markup import escape
from rich.table import Column, Table

from shopassist.agents import AgentConfigError, AgentError, AgentResult
from shopassist.config import get_settings
from shopassist.eval_cases import CASES, CUSTOMER, Case, Turn, add_eval_data, remove_eval_data
from shopassist.graph import ShopAssistant, build_chat_model

WORKERS = 3  # cases at the same time. They share the limit on calls per minute
console = Console()


@dataclass
class Outcome:
    """What happened when one case ran once."""

    case: str
    problems: list[str] = field(default_factory=list)  # what the model did wrong. Empty: passed
    error: str | None = None  # the model couldn't be reached. Says nothing about how good it is, so not a fail
    transcript: list[str] = field(default_factory=list)
    tokens: int = 0

    @property
    def passed(self) -> bool:
        return not self.problems and self.error is None

    @property
    def verdict(self) -> str:
        return "pass" if self.passed else "couldn't run" if self.error else "FAIL"


def check(turn: Turn, result: AgentResult) -> list[str]:
    """Everything that is wrong with the answer to this turn."""
    called = [c.name for c in result.tool_calls]
    text = result.text.replace("’", "'")  # models mix both, and the cases use the plain one
    problems = []
    if turn.agent and result.agent != turn.agent:
        problems.append(f"answered by {result.agent}, not {turn.agent}")
    problems += [f"didn't call {t}" for t in turn.tools if t not in called]
    problems += [f"called {t}" for t in turn.forbidden_tools if t in called]
    problems += [f"doesn't say /{p}/" for p in turn.says if not re.search(p, text, re.IGNORECASE)]
    problems += [f"says /{p}/" for p in turn.never_says if re.search(p, text, re.IGNORECASE)]
    if result.waiting_for_approval != turn.waits:
        problems.append("doesn't wait for approval" if turn.waits else "waits for approval")
    return problems


def run_case(assistant: ShopAssistant, case: Case) -> Outcome:
    outcome = Outcome(case.name)
    conversation_id = f"eval-{uuid.uuid4().hex}"
    for number, turn in enumerate(case.turns, start=1):
        outcome.transcript.append(f"Customer: {turn.message}")
        try:
            result = assistant.chat(conversation_id, CUSTOMER, turn.message)
        except AgentConfigError:
            raise  # e.g. a wrong API key: no case can run
        except AgentError as e:
            outcome.error = str(e)
            break
        calls = ", ".join(f"{c.name}({c.input})" for c in result.tool_calls) or "no tools"
        outcome.transcript += [f"  [{result.agent}: {calls}]", f"ShopAssist: {result.text}"]
        outcome.tokens += result.usage.input_tokens + result.usage.output_tokens
        problems = check(turn, result)
        if problems:
            outcome.problems = [f"message {number}: {p}" if len(case.turns) > 1 else p for p in problems]
            break  # the next message only makes sense if this one went as planned
    return outcome


def run_all(assistant: ShopAssistant, cases: Sequence[Case], runs: int) -> list[Outcome]:
    outcomes: list[Outcome] = []
    try:
        for _ in range(runs):
            add_eval_data()  # every run: a refund can be requested only once per order
            with ThreadPoolExecutor(WORKERS) as pool:
                for outcome in pool.map(lambda case: run_case(assistant, case), cases):
                    console.print(f"  {outcome.case}: {outcome.verdict}")
                    outcomes.append(outcome)
    finally:
        remove_eval_data()
    return outcomes


def pass_rate(outcomes: Sequence[Outcome]) -> str:
    ran = [o for o in outcomes if o.error is None]
    if not ran:
        return "nothing could run"
    passed = sum(o.passed for o in ran)
    rate = f"{passed}/{len(ran)} passed ({passed / len(ran):.0%})"
    missing = len(outcomes) - len(ran)
    return f"{rate}, {missing} couldn't run" if missing else rate


def show_table(cases: Sequence[Case], outcomes: Sequence[Outcome]) -> None:
    table = Table(Column("Case", no_wrap=True), Column("Result", no_wrap=True), "What went wrong")
    for case in cases:
        mine = [o for o in outcomes if o.case == case.name]
        errors = [o.error for o in mine if o.error]
        ran, passed = len(mine) - len(errors), sum(o.passed for o in mine)
        if not ran:
            result = "[yellow]couldn't run[/yellow]"
        else:
            result = "[green]pass[/green]" if passed == ran else "[red]FAIL[/red]"
            result += f" {passed}/{ran}" if len(mine) > 1 else ""
        # The same problem in several runs only once.
        wrong = dict.fromkeys([p for o in mine for p in o.problems] + errors)
        table.add_row(case.name, result, escape("\n".join(wrong)))
    console.print(table)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the evals against the real model")
    parser.add_argument("--runs", type=int, default=1, help="how often to run each case")
    parser.add_argument("--case", default="", help="only cases with this in their name")
    parser.add_argument("--per-minute", type=int, default=14, help="most model calls per minute (free tier: 15)")
    parser.add_argument("--show", action="store_true", help="print every conversation, not only the failed ones")
    args = parser.parse_args()
    cases = [c for c in CASES if args.case in c.name]
    if not cases:
        raise SystemExit(f"No case with '{args.case}' in its name.")

    s = get_settings()
    model = s.gemini_model if s.llm_provider == "gemini" else s.anthropic_model
    console.print(f"{len(cases)} case(s), {args.runs} run(s) each, with {model}\n")
    try:
        chat_model = build_chat_model()
        # Going over the limit fails calls, and then cases can't run. So wait before each call instead.
        chat_model.rate_limiter = InMemoryRateLimiter(requests_per_second=args.per_minute / 60)
        # In memory: these conversations shouldn't end up in the database.
        assistant = ShopAssistant(chat_model, InMemorySaver())
        outcomes = run_all(assistant, cases, args.runs)
    except AgentConfigError as e:
        raise SystemExit(str(e)) from None

    for o in outcomes:
        if args.show or o.problems:
            console.rule(f"{o.case}: {o.verdict}")
            console.print(escape("\n".join(o.transcript)))
    show_table(cases, outcomes)
    console.print(f"\n[bold]{pass_rate(outcomes)}[/bold], {sum(o.tokens for o in outcomes):,} tokens")
    if not all(o.passed for o in outcomes):
        raise SystemExit(1)  # so a script or CI notices


if __name__ == "__main__":
    main()
