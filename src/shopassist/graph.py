"""The agent as a LangGraph graph, with conversations saved in Postgres.

Same idea as the hand-written loop in agents/base.py, drawn as a graph:

    START -> agent --(model asked for tools?)--> tools -> agent -> ... --(final answer)--> END

- agent: calls the model with the system prompt + the conversation so far
- tools: runs the tools the model asked for (our own execute_tool, same as before)

What LangGraph adds over our loop: the state is saved by a "checkpointer" after every step,
keyed by thread_id (our conversation id). With PostgresSaver, a conversation survives an API
restart and is shared by several API processes. Later (day 4) the same saved state lets the
graph pause for a human to approve a refund and continue afterwards.
"""

import json
import logging
import time

from langchain_anthropic import ChatAnthropic
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage, RemoveMessage, SystemMessage, ToolMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.postgres import PostgresSaver
from langgraph.graph import END, START, MessagesState, StateGraph
from psycopg.rows import dict_row
from psycopg_pool import ConnectionPool

from shopassist.agents.base import (
    MAX_TURNS,
    SYSTEM_PROMPT,
    AgentConfigError,
    AgentError,
    AgentResult,
    ToolCall,
    Usage,
    require_key,
)
from shopassist.config import get_settings
from shopassist.locks import conversation_lock
from shopassist.tools import TOOLS, execute_tool

__all__ = [
    "MAX_TURNS",
    "ConversationBusy",
    "ConversationNotFound",
    "ShopAssistant",
    "build_chat_model",
    "postgres_checkpointer",
]

log = logging.getLogger(__name__)

GIVE_UP = "Sorry, I couldn't finish that request. Let me hand you to a human agent."


class ConversationNotFound(LookupError):
    """No such conversation for this customer (it doesn't exist, or belongs to someone else)."""


class ConversationBusy(AgentError):
    """The previous message in this conversation is still being answered, maybe by another process."""


class ShopState(MessagesState):
    """What the checkpointer saves per conversation: the messages, plus who the conversation belongs to.

    customer_id is set by OUR code from the signed-in session on every message. The model can't change it.
    """

    customer_id: int


# ---------------------------------------------------------------- the model
def build_chat_model() -> BaseChatModel:
    """LangChain's chat models do the format translation our GeminiAgent/AnthropicAgent did by hand."""
    s = get_settings()
    if s.llm_provider == "anthropic":
        return ChatAnthropic(
            model=s.anthropic_model,
            api_key=require_key(s.anthropic_api_key, "ANTHROPIC_API_KEY"),
            reasoning_effort=s.anthropic_effort,
            max_tokens=4096,
            timeout=s.model_timeout_seconds,
            max_retries=2,
        )
    return ChatGoogleGenerativeAI(
        model=s.gemini_model,
        google_api_key=require_key(s.gemini_api_key, "GEMINI_API_KEY"),
        thinking_level=s.gemini_thinking_level,
        timeout=s.model_timeout_seconds,
        max_retries=2,  # the default retries for a long time on free-tier rate limits
    )


def _as_agent_error(e: Exception) -> AgentError:
    """Provider errors become the same two errors the rest of the app already handles."""
    name = type(e).__name__
    if "Authentication" in name or "PermissionDenied" in name:
        return AgentConfigError("The API key was rejected. Check your .env file.")
    if "RateLimit" in name:
        return AgentError("Model rate limit reached. Wait a minute and try again.")
    if "Timeout" in name:
        return AgentError("The model took too long to answer. Try again.")
    return AgentError("The assistant is unavailable right now. Try again in a moment.")


# ---------------------------------------------------------------- the graph
def build_graph(model: BaseChatModel, checkpointer: BaseCheckpointSaver):
    model_with_tools = model.bind_tools(TOOLS)  # LangChain accepts our JSON-schema tool definitions as they are

    def agent(state: ShopState) -> dict:
        messages = state["messages"]
        # Model calls since the customer's latest message: the same MAX_TURNS cap as the hand-written loop.
        last_human = max(i for i, m in enumerate(messages) if isinstance(m, HumanMessage))
        turns = sum(isinstance(m, AIMessage) for m in messages[last_human:])
        if turns >= MAX_TURNS:
            log.warning("Stopped after MAX_TURNS=%d model calls without a final answer", MAX_TURNS)
            return {"messages": [AIMessage(content=GIVE_UP)]}

        started = time.perf_counter()
        try:
            # The system prompt is added on every call and never saved, so prompt changes apply to old conversations.
            reply = model_with_tools.invoke([SystemMessage(SYSTEM_PROMPT), *messages])
        except AgentError:
            raise
        except Exception as e:
            log.warning("Model call failed: %s: %s", type(e).__name__, e)
            raise _as_agent_error(e) from e
        usage = reply.usage_metadata or {}
        log.info(
            "Model call %d: %d in / %d out tokens, %.1fs -> %s",
            turns + 1,
            usage.get("input_tokens", 0),
            usage.get("output_tokens", 0),
            time.perf_counter() - started,
            f"wants {len(reply.tool_calls)} tool call(s)" if reply.tool_calls else "final answer",
        )
        return {"messages": [reply]}

    def tools(state: ShopState) -> dict:
        results = []
        for call in state["messages"][-1].tool_calls:
            started = time.perf_counter()
            output, is_error = execute_tool(call["name"], call["args"], state["customer_id"])
            log.log(
                logging.WARNING if is_error else logging.INFO,
                "Tool %s(%s) -> %s, %d chars, %.0f ms",
                call["name"],
                json.dumps(call["args"]),
                "ERROR" if is_error else "ok",
                len(output),
                (time.perf_counter() - started) * 1000,
            )
            log.debug("Tool %s output: %s", call["name"], output)  # DEBUG only: may hold customer details
            results.append(
                ToolMessage(
                    content=output,
                    tool_call_id=call["id"],
                    name=call["name"],
                    status="error" if is_error else "success",
                )
            )
        return {"messages": results}

    def next_step(state: ShopState) -> str:
        last = state["messages"][-1] if state["messages"] else None
        return "tools" if isinstance(last, AIMessage) and last.tool_calls else END

    graph = StateGraph(ShopState)
    graph.add_node("agent", agent)
    graph.add_node("tools", tools)
    graph.add_edge(START, "agent")
    graph.add_conditional_edges("agent", next_step, ["tools", END])
    graph.add_edge("tools", "agent")
    return graph.compile(checkpointer=checkpointer)


# ---------------------------------------------------------------- what the API and CLI use
class ShopAssistant:
    def __init__(self, model: BaseChatModel, checkpointer: BaseCheckpointSaver):
        self.checkpointer = checkpointer
        self.graph = build_graph(model, checkpointer)

    @staticmethod
    def _config(conversation_id: str) -> dict:
        return {"configurable": {"thread_id": conversation_id}}

    def owner(self, conversation_id: str) -> int | None:
        """The customer a conversation belongs to, or None if there's no such conversation."""
        return self.graph.get_state(self._config(conversation_id)).values.get("customer_id")

    def forget(self, conversation_id: str) -> None:
        self.checkpointer.delete_thread(conversation_id)

    def chat(self, conversation_id: str, customer_id: int, text: str) -> AgentResult:
        """Answer one message. A new conversation_id starts a new conversation.

        Two messages answered at once would mix up the saved history, so the second one is refused.
        """
        with conversation_lock(conversation_id) as locked:
            if not locked:
                raise ConversationBusy("Still answering your previous message. Try again shortly.")
            return self._answer(conversation_id, customer_id, text)

    def _answer(self, conversation_id: str, customer_id: int, text: str) -> AgentResult:
        owner = self.owner(conversation_id)
        if owner is not None and owner != customer_id:
            raise ConversationNotFound(conversation_id)
        if owner is not None:
            # A process that crashed mid-answer couldn't clean up. We hold the lock, so nobody is using that turn.
            self._drop_unfinished_turn(conversation_id)

        config = self._config(conversation_id)
        before = len(self.graph.get_state(config).values.get("messages", []))
        log.info("Customer %s sent a message (%d chars) to conversation %s", customer_id, len(text), conversation_id)
        log.debug("Message: %r", text)
        try:
            state = self.graph.invoke({"messages": [HumanMessage(text)], "customer_id": customer_id}, config)
        except Exception:
            self._drop_unfinished_turn(conversation_id)
            raise

        new = state["messages"][before:]
        replies = [m for m in new if isinstance(m, AIMessage)]
        usage = Usage(api_calls=sum(m.usage_metadata is not None for m in replies))
        for m in replies:
            usage.input_tokens += (m.usage_metadata or {}).get("input_tokens", 0)
            usage.output_tokens += (m.usage_metadata or {}).get("output_tokens", 0)
        calls = [ToolCall(c["id"], c["name"], c["args"]) for m in replies for c in m.tool_calls]
        log.info(
            "Answered with %d model call(s), %d tool call(s), %d in / %d out tokens in total",
            usage.api_calls,
            len(calls),
            usage.input_tokens,
            usage.output_tokens,
        )
        return AgentResult(_text(replies[-1]), usage, calls)

    def _drop_unfinished_turn(self, conversation_id: str) -> None:
        """After a failure (e.g. a rate limit), remove everything after the last answer so the customer can retry."""
        config = self._config(conversation_id)
        messages = self.graph.get_state(config).values.get("messages", [])
        answered = [i for i, m in enumerate(messages) if isinstance(m, AIMessage) and not m.tool_calls]
        if not answered:
            self.forget(conversation_id)  # the first message failed: leave no empty conversation behind
            return
        unfinished = messages[answered[-1] + 1 :]
        if unfinished:
            self.graph.update_state(
                config, {"messages": [RemoveMessage(id=m.id) for m in unfinished]}, as_node="agent"
            )


def _text(message: AIMessage) -> str:
    """The answer's text. Some models return a list of content blocks (text, thinking...) instead of a string."""
    if isinstance(message.content, str):
        return message.content
    return "".join(b.get("text", "") for b in message.content if isinstance(b, dict) and b.get("type") == "text")


# ---------------------------------------------------------------- the checkpointer
def postgres_checkpointer() -> PostgresSaver:
    """Conversation memory in our own Postgres database (its own tables, created by setup())."""
    url = get_settings().database_url.replace("postgresql+psycopg://", "postgresql://")  # SQLAlchemy URL -> plain
    # These connection settings are what PostgresSaver requires.
    pool = ConnectionPool(url, kwargs={"autocommit": True, "prepare_threshold": 0, "row_factory": dict_row}, open=True)
    checkpointer = PostgresSaver(pool)
    checkpointer.setup()  # creates the checkpoint tables if they don't exist yet; safe to run every time
    return checkpointer
