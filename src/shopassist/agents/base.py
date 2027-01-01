"""The agent loop, written by hand and shared by every provider.

This is the core idea behind every agent framework (LangGraph, CrewAI, the Agent SDK):

    while True:
        turn = LLM(history + tool schemas)
        if the model asked for tools  -> run them, add the results to history, loop again
        otherwise                     -> return its answer

BaseAgent owns the loop. Each provider (AnthropicAgent, GeminiAgent) only translates between
our types (ToolCall, ToolResult, ModelTurn) and its own API format.
"""

import json
import logging
import time
from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from pydantic import SecretStr

from shopassist.config import get_settings
from shopassist.tools import execute_tool

MAX_TURNS = 8  # hard cap so a confused model can't loop (and spend) forever

log = logging.getLogger(__name__)

SYSTEM_PROMPT = """You are ShopAssist, the customer-support and shopping assistant for an \
online electronics & lifestyle store.

You can search the product catalog, search the store's policy documents, and look up the \
signed-in customer's orders using your tools.

Facts:
- Only state facts that a tool returned in this conversation. Always use a tool for products, \
prices, stock or orders, and never invent them.
- For questions about store policies or how the website works (returns, refunds, shipping, \
warranty, payment, ordering, cancelling, contacting support), call search_policies and answer \
only from the sections it returns. Say which policy your answer comes from.
- If search_policies returns nothing that answers the question, say you don't have that \
information and suggest contacting our support team. Never fill gaps with typical or "usually" \
answers.
- If an order lookup fails, say so plainly and offer to list the customer's recent orders.

What you cannot do:
- You cannot place orders, issue refunds, cancel orders, or change addresses. If asked, say so \
and suggest contacting our support team. Never claim you have passed on or noted a request. \
You can still share product details from the catalog.

Style:
- Be concise and friendly. Use short bullet points for lists of products or order items.
"""


class AgentError(Exception):
    """The model call failed. The message is safe to show; the user can simply try again."""


class ModelLimitReached(AgentError):
    """The provider refused the call because our quota is used up (for this minute or for the day)."""


class AgentConfigError(AgentError):
    """The setup is wrong (e.g. a missing API key). Retrying won't help."""


@dataclass
class ToolCall:
    """The model asking us to run a tool."""

    id: str | None
    name: str
    input: dict[str, Any]


@dataclass
class ToolResult:
    """What we send back after running it."""

    call: ToolCall
    output: str  # JSON
    is_error: bool


@dataclass
class ModelTurn:
    """One reply from the model, in our own format."""

    text: str
    tool_calls: list[ToolCall]
    input_tokens: int = 0
    output_tokens: int = 0


@dataclass
class Usage:
    input_tokens: int = 0
    output_tokens: int = 0
    api_calls: int = 0


@dataclass
class AgentResult:
    text: str
    usage: Usage
    tool_calls: list[ToolCall] = field(default_factory=list)
    agent: str | None = None  # which specialist answered (graph.py only; the day 1 loop has just one agent)
    waiting_for_approval: bool = False  # graph.py only: paused until a person decides on a refund


# Optional callback so the CLI (and later the API) can show tool calls live.
OnEvent = Callable[[str, dict[str, Any]], None]


class BaseAgent(ABC):
    def __init__(self, customer_id: int):
        self.customer_id = customer_id  # from the signed-in session, never from the model
        self.settings = get_settings()
        # Conversation memory, in the provider's own message format.
        # The APIs are stateless, so all of it is resent on every call.
        self.history: list[Any] = []

    # ---- each provider implements these three ----
    @abstractmethod
    def _add_user_message(self, text: str) -> None:
        """Add the customer's message to history."""

    @abstractmethod
    def _call_model(self) -> ModelTurn:
        """Send history to the model, add its reply to history, and return it."""

    @abstractmethod
    def _add_tool_results(self, results: list[ToolResult]) -> None:
        """Add all tool results to history as ONE message."""

    # ---- shared ----
    def chat(self, user_text: str, on_event: OnEvent | None = None) -> AgentResult:
        """Answer one customer message, running tools as needed."""
        start = len(self.history)
        try:
            return self._run_loop(user_text, on_event or (lambda *_: None))
        except Exception:
            # e.g. a rate limit: drop the unfinished turn so the user can simply retry
            del self.history[start:]
            raise

    def _run_loop(self, user_text: str, emit: OnEvent) -> AgentResult:
        usage = Usage()
        all_calls: list[ToolCall] = []
        # The message itself only at DEBUG: customer text can hold personal data, so keep it out of normal logs.
        log.info(
            "Customer %s sent a message (%d chars), history has %d item(s)",
            self.customer_id,
            len(user_text),
            len(self.history),
        )
        log.debug("Message: %r", user_text)
        self._add_user_message(user_text)

        for turn_no in range(1, MAX_TURNS + 1):
            started = time.perf_counter()
            turn = self._call_model()
            usage.api_calls += 1
            usage.input_tokens += turn.input_tokens
            usage.output_tokens += turn.output_tokens
            log.info(
                "Model call %d: %d in / %d out tokens, %.1fs -> %s",
                turn_no,
                turn.input_tokens,
                turn.output_tokens,
                time.perf_counter() - started,
                f"wants {len(turn.tool_calls)} tool call(s)" if turn.tool_calls else "final answer",
            )

            if not turn.tool_calls:
                log.info(
                    "Answered with %d model call(s), %d tool call(s), %d in / %d out tokens in total",
                    usage.api_calls,
                    len(all_calls),
                    usage.input_tokens,
                    usage.output_tokens,
                )
                return AgentResult(turn.text, usage, all_calls)

            all_calls.extend(turn.tool_calls)
            self._add_tool_results([self._run_tool(call, emit) for call in turn.tool_calls])

        log.warning("Stopped after MAX_TURNS=%d model calls without a final answer", MAX_TURNS)
        return AgentResult(
            "Sorry, I couldn't finish that request. Let me hand you to a human agent.", usage, all_calls
        )

    def _run_tool(self, call: ToolCall, emit: OnEvent) -> ToolResult:
        emit("tool_call", {"name": call.name, "input": call.input})
        started = time.perf_counter()
        output, is_error = execute_tool(call.name, call.input, self.customer_id)
        log.log(
            logging.WARNING if is_error else logging.INFO,
            "Tool %s(%s) -> %s, %d chars, %.0f ms",
            call.name,
            json.dumps(call.input),
            "ERROR" if is_error else "ok",
            len(output),
            (time.perf_counter() - started) * 1000,
        )
        # Exactly what the model will read. DEBUG only: order results contain the customer's details.
        log.debug("Tool %s output: %s", call.name, output)
        emit("tool_result", {"name": call.name, "output": output, "error": is_error})
        return ToolResult(call, output, is_error)


def require_key(key: SecretStr | None, env_name: str) -> str:
    """Return the API key, or explain which setting is missing."""
    if not key or not key.get_secret_value():
        raise AgentConfigError(f"{env_name} is missing. Add it to your .env file.")
    return key.get_secret_value()
