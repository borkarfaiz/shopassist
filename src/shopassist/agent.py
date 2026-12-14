"""The agent loop, written by hand with the raw Anthropic SDK.

This is the core idea behind every agent framework (LangGraph, CrewAI, the Agent SDK):

    while True:
        response = LLM(conversation + tool schemas)
        if the model is done          -> return its answer
        if the model asked for tools  -> run them, append the results, loop again

Everything else (memory, routing, human approval) is built around this loop.
On day 3 we replace it with LangGraph. Being able to explain this file makes the
framework easy to explain in an interview.
"""

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import anthropic

from shopassist.config import get_settings
from shopassist.tools import TOOLS, execute_tool

MAX_TURNS = 8  # hard cap so a confused model can't loop (and spend) forever

SYSTEM_PROMPT = """You are ShopAssist, the customer-support and shopping assistant for an \
online electronics & lifestyle store.

You can search the product catalog and look up the signed-in customer's orders using your tools.
- Always use a tool for facts about products, prices, stock or orders. Never invent them.
- If an order lookup fails, say so plainly and offer to list the customer's recent orders.
- Be concise and friendly. Use short bullet points for lists of products or order items.
- You cannot yet issue refunds, cancel orders, or change addresses. If asked, explain that a \
human agent will follow up.
"""


@dataclass
class Usage:
    input_tokens: int = 0
    output_tokens: int = 0
    api_calls: int = 0


@dataclass
class AgentResult:
    text: str
    usage: Usage
    tool_calls: list[dict[str, Any]] = field(default_factory=list)


# Optional callback so the CLI (and later the API) can show tool calls live.
OnEvent = Callable[[str, dict[str, Any]], None]


class ShopAssistAgent:
    def __init__(self, customer_id: int, client: anthropic.Anthropic | None = None):
        self.customer_id = customer_id
        self.settings = get_settings()
        # pydantic-settings reads .env but doesn't export it, so pass the key in explicitly.
        key = self.settings.anthropic_api_key
        self.client = client or anthropic.Anthropic(api_key=(key and key.get_secret_value()) or None)
        # Conversation memory for this session. The API is stateless, so we resend it every call.
        self.messages: list[dict[str, Any]] = []

    def _call_model(self):
        return self.client.beta.messages.create(
            model=self.settings.anthropic_model,
            max_tokens=16000,
            system=SYSTEM_PROMPT,
            tools=TOOLS,
            messages=self.messages,
            output_config={"effort": self.settings.anthropic_effort},
            # If a safety classifier declines, the API retries on a fallback model
            # automatically instead of returning a refusal.
            betas=["server-side-fallback-2026-07-01"],
            fallbacks="default",
        )

    def chat(self, user_text: str, on_event: OnEvent | None = None) -> AgentResult:
        emit = on_event or (lambda *_: None)
        usage = Usage()
        tool_calls: list[dict[str, Any]] = []
        self.messages.append({"role": "user", "content": user_text})

        for _ in range(MAX_TURNS):
            response = self._call_model()
            usage.api_calls += 1
            usage.input_tokens += response.usage.input_tokens
            usage.output_tokens += response.usage.output_tokens

            # Append the FULL content (text + tool_use + thinking blocks), not just the text.
            # The next request has to see exactly what the model produced.
            self.messages.append({"role": "assistant", "content": response.content})

            if response.stop_reason == "tool_use":
                results = []
                for block in response.content:
                    if block.type != "tool_use":
                        continue
                    emit("tool_call", {"name": block.name, "input": block.input})
                    output, is_error = execute_tool(block.name, block.input, self.customer_id)
                    emit("tool_result", {"name": block.name, "output": output, "error": is_error})
                    tool_calls.append({"name": block.name, "input": block.input, "is_error": is_error})
                    results.append(
                        {
                            "type": "tool_result",
                            "tool_use_id": block.id,  # must match the tool_use block
                            "content": output,
                            "is_error": is_error,
                        }
                    )
                # ALL results go back in ONE user message (this keeps parallel tool calls working).
                self.messages.append({"role": "user", "content": results})
                continue

            if response.stop_reason == "pause_turn":
                continue  # server paused a long turn; resend to let it carry on

            if response.stop_reason == "refusal":
                return AgentResult("Sorry, I can't help with that request.", usage, tool_calls)

            # end_turn (normal finish) or max_tokens
            text = "".join(b.text for b in response.content if b.type == "text").strip()
            if response.stop_reason == "max_tokens":
                text += "\n\n[response truncated]"
            return AgentResult(text, usage, tool_calls)

        return AgentResult(
            "Sorry, I couldn't finish that request. Let me hand you to a human agent.",
            usage,
            tool_calls,
        )
