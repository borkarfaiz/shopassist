"""The agents as a LangGraph graph, with conversations saved in Postgres.

A supervisor picks who answers, then that specialist runs the same loop as agents/base.py:

    START -> supervisor -> product | order | returns --(asked for tools?)--> tools -> same specialist -> ...
                                                     --(final answer)------> END

    tools --(refund requested?)--> approval (pauses until a person decides) --> same specialist

- supervisor: one small model call per customer message; only decides who answers
- product, order, returns: call the model with their own prompt and tools (specialists.py) + the conversation
- tools: runs the tools the specialist asked for (our own execute_tool, same as before)
- approval: interrupt() stops the graph here. The state stays in Postgres, so it can wait for days

What LangGraph adds over our loop: the state is saved by a "checkpointer" after every step,
keyed by thread_id (our conversation id). With PostgresSaver, a conversation survives an API
restart and is shared by several API processes. The same saved state lets the graph pause for a
person to approve a refund and continue afterwards, even in another process.
"""

import json
import logging
import time
from collections.abc import Callable
from typing import Literal, TypedDict

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    HumanMessage,
    RemoveMessage,
    SystemMessage,
    ToolMessage,
)
from langchain_core.runnables import Runnable, RunnableConfig
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.postgres import PostgresSaver
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.types import Command, interrupt
from psycopg.rows import dict_row
from psycopg_pool import ConnectionPool

from shopassist.agents.base import (
    MAX_TURNS,
    AgentConfigError,
    AgentError,
    AgentResult,
    ModelLimitReached,
    ToolCall,
    Usage,
    require_key,
)
from shopassist.config import get_settings
from shopassist.locks import conversation_lock
from shopassist.models import Refund
from shopassist.refunds import refund_status, refunds_requested_in
from shopassist.specialists import DEFAULT_SPECIALIST, SPECIALISTS, SUPERVISOR_PROMPT, parse_route
from shopassist.tools import REFUND_TOOL, TOOLS, execute_refund_request, execute_tool

__all__ = [
    "MAX_TURNS",
    "ConversationBusy",
    "ConversationNotFound",
    "ConversationStatus",
    "NotWaitingForDecision",
    "ShopAssistant",
    "WaitingForApproval",
    "build_chat_model",
    "postgres_checkpointer",
]

log = logging.getLogger(__name__)

GIVE_UP = "Sorry, I couldn't finish that request. Let me hand you to a human agent."
WAITING = (
    "Your refund request for order #{order_id} ({amount}) is with our team for approval. This chat is paused until "
    "they decide. For anything else, please start a new conversation."
)
# Used when the model didn't put a decision into words (a rate limit, a crash, or it asked for the next refund).
DECIDED = {
    "approved": "Our team approved the refund for order #{order_id} ({amount}).",
    "rejected": "Our team did not approve the refund for order #{order_id}. "
    "Please contact our support team if you have questions.",
}
ROUTING_CONTEXT = 6  # how many recent messages the supervisor reads: enough for "and the blue one?"


class ConversationNotFound(LookupError):
    """No such conversation for this customer (it doesn't exist, or belongs to someone else)."""


class ConversationBusy(AgentError):
    """The previous message in this conversation is still being answered, maybe by another process."""


class WaitingForApproval(AgentError):
    """The conversation is paused on a refund, so it takes no messages until a person has decided."""


class NotWaitingForDecision(Exception):
    """Nothing to continue: the conversation isn't paused, or its refund hasn't been decided yet."""


ConversationStatus = Literal["ready", "answering", "waiting_for_approval"]


class PendingRefund(TypedDict):
    """The refund a conversation is paused on. Plain values, because the checkpointer saves it as JSON."""

    refund_id: int
    order_id: int
    amount: str
    tool_call_id: str  # the model's request_refund call, which gets its result only after the decision


class ShopState(MessagesState):
    """What the checkpointer saves per conversation. All specialists share the same messages.

    customer_id is set by OUR code from the signed-in session on every message. The model can't change it.
    """

    customer_id: int
    specialist: str  # who answers the current message; set by the supervisor
    routing_usage: dict | None  # tokens of the supervisor's latest call, which isn't in the messages
    refund: PendingRefund | None  # set while the conversation is paused, None otherwise


# ---------------------------------------------------------------- the model
def build_chat_model() -> BaseChatModel:
    """LangChain's chat models do the format translation our GeminiAgent/AnthropicAgent did by hand.

    Imported only when chosen: a provider's library is slow to load, which counts on a small host.
    """
    s = get_settings()
    if s.llm_provider == "anthropic":
        from langchain_anthropic import ChatAnthropic

        return ChatAnthropic(
            model=s.anthropic_model,
            api_key=require_key(s.anthropic_api_key, "ANTHROPIC_API_KEY"),
            reasoning_effort=s.anthropic_effort,
            max_tokens=4096,
            timeout=s.model_timeout_seconds,
            max_retries=2,
        )
    from langchain_google_genai import ChatGoogleGenerativeAI

    return ChatGoogleGenerativeAI(
        model=s.gemini_model,
        google_api_key=require_key(s.gemini_api_key, "GEMINI_API_KEY"),
        thinking_level=s.gemini_thinking_level,
        timeout=s.model_timeout_seconds,
        max_retries=2,  # the default retries for a long time on free-tier rate limits
    )


# Shown to visitors when the provider's quota is used up, for this minute or for the day: we can't tell which.
LIMIT_REACHED = (
    "We've reached our limit for now, and we're working on improving it. "
    "Thank you for visiting! Please try again a little later."
)


def _as_agent_error(e: Exception) -> AgentError:
    """Provider errors become the same two errors the rest of the app already handles."""
    name = type(e).__name__
    if "Authentication" in name or "PermissionDenied" in name:
        return AgentConfigError("The API key was rejected. Check your .env file.")
    if "RateLimit" in name:
        return ModelLimitReached(LIMIT_REACHED)
    if "Timeout" in name:
        return AgentError("The model took too long to answer. Try again.")
    return AgentError("The assistant is unavailable right now. Try again in a moment.")


# ---------------------------------------------------------------- the graph
def _call(model: Runnable, messages: list[BaseMessage], who: str) -> AIMessage:
    """One model call, with its log line. Provider errors become AgentError here and nowhere else."""
    started = time.perf_counter()
    try:
        reply = model.invoke(messages)
    except AgentError:
        raise
    except Exception as e:
        log.warning("Model call failed (%s): %s: %s", who, type(e).__name__, e)
        raise _as_agent_error(e) from e
    usage = reply.usage_metadata or {}
    log.info(
        "Model call (%s): %d in / %d out tokens, %.1fs -> %s",
        who,
        usage.get("input_tokens", 0),
        usage.get("output_tokens", 0),
        time.perf_counter() - started,
        f"wants {len(reply.tool_calls)} tool call(s)" if reply.tool_calls else "text",
    )
    return reply


def _transcript(messages: list[BaseMessage]) -> str:
    """The last few messages as plain text for the supervisor. Tool calls and their results are left out:
    they are long, they can hold customer details, and they aren't needed to see the topic."""
    lines = []
    for m in messages:
        if isinstance(m, HumanMessage):
            lines.append(f"Customer: {m.text}")
        elif isinstance(m, AIMessage) and not m.tool_calls:
            lines.append(f"Assistant: {_text(m)}")
    return "\n".join(lines[-ROUTING_CONTEXT:])


def build_graph(model: BaseChatModel, checkpointer: BaseCheckpointSaver):
    def supervisor(state: ShopState) -> dict:
        """Only decides who answers. Its reply goes in `specialist`, not in the messages, so it never
        shows up in the conversation and doesn't count towards MAX_TURNS."""
        previous = state.get("specialist")
        question = f"Answered last: {previous or 'nobody yet'}\n\n{_transcript(state['messages'])}"
        reply = _call(model, [SystemMessage(SUPERVISOR_PROMPT), HumanMessage(question)], "supervisor")
        chosen = parse_route(_text(reply))
        if chosen is None:
            chosen = previous or DEFAULT_SPECIALIST
            log.warning("Supervisor's reply named no single specialist, using %s: %r", chosen, _text(reply)[:80])
        log.info("Supervisor -> %s", chosen)
        return {"specialist": chosen, "routing_usage": reply.usage_metadata}

    def specialist_node(name: str):
        """The day 3a agent node, with this specialist's prompt and tools."""
        specialist = SPECIALISTS[name]
        model_with_tools = model.bind_tools([t for t in [*TOOLS, REFUND_TOOL] if t["name"] in specialist.tools])

        def node(state: ShopState) -> dict:
            messages = state["messages"]
            # Model calls since the customer's latest message: the same MAX_TURNS cap as the hand-written loop.
            last_human = max(i for i, m in enumerate(messages) if isinstance(m, HumanMessage))
            turns = sum(isinstance(m, AIMessage) for m in messages[last_human:])
            if turns >= MAX_TURNS:
                log.warning("Stopped after MAX_TURNS=%d model calls without a final answer", MAX_TURNS)
                return {"messages": [AIMessage(content=_untold_decision(messages) or GIVE_UP)]}
            # The system prompt is added on every call and never saved, so prompt changes apply to old conversations.
            reply = _call(model_with_tools, [SystemMessage(specialist.prompt), *messages], f"{name} {turns + 1}")
            return {"messages": [reply]}

        return node

    def tools(state: ShopState, config: RunnableConfig) -> dict:
        allowed = SPECIALISTS[state["specialist"]].tools
        results = []
        refund: PendingRefund | None = None
        for call in state["messages"][-1].tool_calls:
            started = time.perf_counter()
            if call["name"] == REFUND_TOOL["name"] and call["name"] in allowed:
                if refund:
                    output, is_error = json.dumps({"error": "One refund at a time: ask again after this one."}), True
                else:
                    conversation_id = config["configurable"]["thread_id"]
                    saved = execute_refund_request(call["args"], state["customer_id"], conversation_id)
                    if not isinstance(saved, str):
                        # No result yet: the approval node adds it once a person has decided.
                        refund = _pause_on(saved, call["id"])
                        continue
                    output, is_error = saved, True
            elif call["name"] in allowed:
                output, is_error = execute_tool(call["name"], call["args"], state["customer_id"])
            else:
                # The shared history shows other specialists' tool calls, so a model may copy one it wasn't given.
                output, is_error = json.dumps({"error": f"You can only use: {', '.join(allowed)}."}), True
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
        return {"messages": results, "refund": refund}

    def approval(state: ShopState) -> dict:
        """Pause until a person has decided. Resuming runs this node again FROM THE TOP, and interrupt() then
        returns the decision instead of pausing. So nothing before it may have side effects: the request was
        already saved in the tools node."""
        refund = state["refund"]
        decision = interrupt(dict(refund))
        result = ToolMessage(
            content=json.dumps({"order_id": refund["order_id"], "amount": refund["amount"], "decision": decision}),
            tool_call_id=refund["tool_call_id"],
            name=REFUND_TOOL["name"],
        )
        return {"messages": [result], "refund": None}

    def after_tools(state: ShopState) -> str:
        return "approval" if state["refund"] else state["specialist"]

    def chosen_specialist(state: ShopState) -> str:
        return state["specialist"]

    def next_step(state: ShopState) -> str:
        last = state["messages"][-1] if state["messages"] else None
        return "tools" if isinstance(last, AIMessage) and last.tool_calls else END

    names = list(SPECIALISTS)
    graph = StateGraph(ShopState)
    graph.add_node("supervisor", supervisor)
    graph.add_node("tools", tools)
    graph.add_node("approval", approval)
    graph.add_edge(START, "supervisor")
    graph.add_conditional_edges("supervisor", chosen_specialist, names)
    for name in names:
        graph.add_node(name, specialist_node(name))
        graph.add_conditional_edges(name, next_step, ["tools", END])
    graph.add_conditional_edges("tools", after_tools, ["approval", *names])  # back to whoever asked for the tools
    graph.add_conditional_edges("approval", chosen_specialist, names)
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

    def messages(self, conversation_id: str) -> list[tuple[Literal["user", "assistant"], str]]:
        """What the customer saw: their messages and the final answers, without tool calls and results.

        A refund decision that no answer has told them yet is shown as a fixed text.
        """
        saved = self.graph.get_state(self._config(conversation_id)).values.get("messages", [])
        shown = []
        for i, m in enumerate(saved):
            if isinstance(m, HumanMessage):
                shown.append(("user", m.text))
            elif _is_answer(m):
                shown.append(("assistant", _text(m)))
            elif decision := _decision(m):
                # An answer tells the decision right before it. An earlier one was followed by another refund request.
                later = (_is_answer(n) for n in saved[i + 1 :] if _is_answer(n) or _decision(n))
                if not next(later, False):
                    shown.append(("assistant", _decided_text(decision)))
        return shown

    def status(self, conversation_id: str) -> ConversationStatus:
        state = self.graph.get_state(self._config(conversation_id)).values
        if state.get("refund"):
            return "waiting_for_approval"
        if _is_answer(state["messages"][-1]):
            return "ready"
        # After a decision the pause is over a few seconds before the specialist has written its answer.
        if _untold_decision(state["messages"]):
            with conversation_lock(conversation_id) as nobody_is_answering:
                if nobody_is_answering:  # the process died before the answer. messages() shows the decision
                    return "ready"
        return "answering"

    def forget(self, conversation_id: str) -> None:
        self.checkpointer.delete_thread(conversation_id)

    def chat(
        self, conversation_id: str, customer_id: int, text: str, on_token: Callable[[str], None] | None = None
    ) -> AgentResult:
        """Answer one message. A new conversation_id starts a new conversation.

        on_token, if given, gets the answer's text piece by piece while the model writes it. The complete
        answer is always the return value.
        Two messages answered at once would mix up the saved history, so the second one is refused.
        """
        with conversation_lock(conversation_id) as locked:
            if not locked:
                raise ConversationBusy("Still answering your previous message. Try again shortly.")
            return self._answer(conversation_id, customer_id, text, on_token)

    def continue_after_decision(self, conversation_id: str) -> AgentResult:
        """Wake up a conversation that waited for a refund decision, and let the specialist tell the customer.

        The decision is read from the refunds table, so save it first (refunds.decide_refund). If this fails,
        the conversation is still paused and it can be called again.
        """
        with conversation_lock(conversation_id) as locked:
            if not locked:
                raise ConversationBusy("This conversation is being answered right now. Try again shortly.")
            return self._continue(conversation_id)

    def _pending_refund(self, conversation_id: str) -> PendingRefund | None:
        """The refund this conversation is paused on. Call it while holding the lock: it may restore a lost pause."""
        state = self.graph.get_state(self._config(conversation_id)).values
        return state.get("refund") or self._restore_pause(conversation_id, state.get("messages", []))

    def _restore_pause(self, conversation_id: str, messages: list[BaseMessage]) -> PendingRefund | None:
        """If the process died after saving a refund request but before the graph saved its pause, pause now."""
        unanswered = messages[-1].tool_calls if messages and isinstance(messages[-1], AIMessage) else []
        calls = [c for c in unanswered if c["name"] == REFUND_TOOL["name"]]
        if not calls:
            return None
        decided = {d["order_id"] for m in messages if (d := _decision(m))}
        saved = next((r for r in refunds_requested_in(conversation_id) if r.order_id not in decided), None)
        if saved is None:
            return None
        call = next((c for c in calls if str(c["args"].get("order_id")) == str(saved.order_id)), calls[0])
        refund = _pause_on(saved, call["id"])
        # Every other tool call needs a result too, and theirs were lost.
        lost = json.dumps({"error": "Interrupted. Try again."})
        results = [
            ToolMessage(content=lost, tool_call_id=c["id"], name=c["name"], status="error")
            for c in unanswered
            if c["id"] != call["id"]
        ]
        log.warning("Conversation %s lost its pause, waiting for refund %s again", conversation_id, saved.id)
        self.graph.update_state(
            self._config(conversation_id), {"messages": results, "refund": refund}, as_node="tools"
        )
        return refund

    def _tell_decision(self, conversation_id: str) -> dict:
        """If the last decision has no answer yet, add a fixed text as the answer. Returns the state."""
        config = self._config(conversation_id)
        state = self.graph.get_state(config).values
        messages = state["messages"]
        if text := _untold_decision(messages):
            decided = max(i for i, m in enumerate(messages) if _decision(m))
            # Whatever the specialist started after it is unfinished, maybe a tool call without its result.
            unfinished = [RemoveMessage(id=m.id) for m in messages[decided + 1 :]]
            answer = AIMessage(content=text)
            self.graph.update_state(config, {"messages": [*unfinished, answer]}, as_node=state["specialist"])
        return self.graph.get_state(config).values

    def _continue(self, conversation_id: str) -> AgentResult:
        refund = self._pending_refund(conversation_id)
        if refund is None:
            messages = self.graph.get_state(self._config(conversation_id)).values.get("messages", [])
            if not _untold_decision(messages):
                raise NotWaitingForDecision("This conversation isn't waiting for a refund decision.")
            log.warning("Conversation %s stopped before the customer was told the decision", conversation_id)
            state = self._tell_decision(conversation_id)
            return self._result(state, len(state["messages"]) - 1, routing_usage=None)
        decision = refund_status(refund["refund_id"])
        if decision == "pending":
            raise NotWaitingForDecision(f"Refund request {refund['refund_id']} hasn't been decided yet.")

        config = self._config(conversation_id)
        before = len(self.graph.get_state(config).values["messages"])
        log.info("Continuing conversation %s: refund %s was %s", conversation_id, refund["refund_id"], decision)
        try:
            state = self._run(Command(resume=decision), config, on_token=None)
        except Exception as e:
            pending = self._pending_refund(conversation_id)
            if pending and pending["refund_id"] == refund["refund_id"]:
                raise  # never got past the pause: it can simply be continued again
            # The decision is in the conversation, but the model couldn't put it into words. Dropping the turn
            # (what a failed message does) would hide the outcome from the customer, so say it ourselves.
            log.warning("No answer from the model after the decision (%s), using a fixed text", type(e).__name__)
            # Paused on the next refund already? Then messages() shows this decision.
            state = self.graph.get_state(config).values if pending else self._tell_decision(conversation_id)
        return self._result(state, before, routing_usage=None)

    def _answer(
        self, conversation_id: str, customer_id: int, text: str, on_token: Callable[[str], None] | None
    ) -> AgentResult:
        owner = self.owner(conversation_id)
        if owner is not None and owner != customer_id:
            raise ConversationNotFound(conversation_id)
        if refund := self._pending_refund(conversation_id):
            raise WaitingForApproval(WAITING.format(**refund))
        if owner is not None:
            # A process that crashed mid-answer couldn't clean up. We hold the lock, so nobody is using that turn.
            self._drop_unfinished_turn(conversation_id)

        config = self._config(conversation_id)
        before = len(self.graph.get_state(config).values.get("messages", []))
        log.info("Customer %s sent a message (%d chars) to conversation %s", customer_id, len(text), conversation_id)
        log.debug("Message: %r", text)
        try:
            state = self._run({"messages": [HumanMessage(text)], "customer_id": customer_id}, config, on_token)
        except Exception:
            # Once the refund request is saved, the turn is paused rather than failed: keep it.
            if not self._pending_refund(conversation_id):
                self._drop_unfinished_turn(conversation_id)
            raise
        return self._result(state, before, state["routing_usage"])

    def _result(self, state: dict, before: int, routing_usage: dict | None) -> AgentResult:
        """Everything that happened since message number `before`: the answer, or that we're waiting for approval."""
        new = state["messages"][before:]
        replies = [m for m in new if isinstance(m, AIMessage)]
        # The supervisor's call, plus the specialist's. Our own texts (GIVE_UP, DECIDED) have no usage: not a call.
        calls_made = [u for u in [routing_usage, *(m.usage_metadata for m in replies)] if u is not None]
        usage = Usage(api_calls=len(calls_made))
        for tokens in calls_made:
            usage.input_tokens += tokens.get("input_tokens", 0)
            usage.output_tokens += tokens.get("output_tokens", 0)
        calls = [ToolCall(c["id"], c["name"], c["args"]) for m in replies for c in m.tool_calls]
        log.info(
            "Answered by %s with %d model call(s), %d tool call(s), %d in / %d out tokens in total",
            state["specialist"],
            usage.api_calls,
            len(calls),
            usage.input_tokens,
            usage.output_tokens,
        )
        refund = state.get("refund")
        if refund:
            log.info("Paused: refund %s waits for approval", refund["refund_id"])
        # The waiting text isn't saved as a message: the history still has a tool call without its result, and the
        # result must come next.
        text = WAITING.format(**refund) if refund else _text(replies[-1])
        log.debug("Reply: %r", text)  # DEBUG only, like the customer's message: may hold customer details
        return AgentResult(text, usage, calls, agent=state["specialist"], waiting_for_approval=bool(refund))

    def _run(self, new_input: dict | Command, config: dict, on_token: Callable[[str], None] | None) -> dict:
        """Run the graph until it ends or pauses, and return its state, passing on the text as it is written."""
        state: dict = {}
        speaking = None  # id of the message whose text was passed on last
        received = sent = 0
        # "values" is the whole state after each step. "messages" is every piece of text a model writes, and
        # asking for it is also what makes LangChain call the model in streaming mode.
        for mode, data in self.graph.stream(
            new_input, config, stream_mode=["values", "messages"] if on_token else ["values"]
        ):
            received += 1
            if mode == "values":
                state = data
                log.debug("Stream %d: state after a step, %d message(s) so far", received, len(data["messages"]))
                continue
            message, metadata = data
            node, piece = metadata["langgraph_node"], _text(message)
            # Customers only see the specialists: not the supervisor's "order", and not raw tool results.
            send = node in SPECIALISTS and piece != ""
            log.debug("Stream %d: %s from %s: %.60r", received, "SEND" if send else "skip", node, piece)
            if send:
                sent += 1
                if speaking not in (None, message.id):
                    on_token("\n\n")  # e.g. "Let me look that up." before a tool call, then the answer
                speaking = message.id
                on_token(piece)
        if on_token and state.get("refund"):
            on_token(("\n\n" if speaking else "") + WAITING.format(**state["refund"]))
        if on_token:
            log.info("Stream ended: %d item(s) from the graph, %d piece(s) of text sent on", received, sent)
        return state

    def _drop_unfinished_turn(self, conversation_id: str) -> None:
        """After a failure (e.g. a rate limit), remove everything after the last answer so the customer can retry.
        Except a refund decision: that is final, so the customer has to hear it."""
        config = self._config(conversation_id)
        messages = self.graph.get_state(config).values.get("messages", [])
        if _untold_decision(messages):
            self._tell_decision(conversation_id)
            return
        answered = [i for i, m in enumerate(messages) if _is_answer(m)]
        if not answered:
            self.forget(conversation_id)  # the first message failed: leave no empty conversation behind
            return
        unfinished = messages[answered[-1] + 1 :]
        if unfinished:
            # As if a specialist had just given the last answer: the graph then has nothing left to run.
            self.graph.update_state(
                config, {"messages": [RemoveMessage(id=m.id) for m in unfinished]}, as_node=DEFAULT_SPECIALIST
            )


def _is_answer(message: BaseMessage) -> bool:
    """A final answer, as opposed to a request for tools."""
    return isinstance(message, AIMessage) and not message.tool_calls


def _pause_on(saved: Refund, tool_call_id: str) -> PendingRefund:
    return PendingRefund(
        refund_id=saved.id, order_id=saved.order_id, amount=f"${saved.amount:,.2f}", tool_call_id=tool_call_id
    )


def _decision(message: BaseMessage) -> dict | None:
    """What the approval node saved (order_id, amount, decision), or None for any other message."""
    if isinstance(message, ToolMessage) and message.name == REFUND_TOOL["name"] and message.status != "error":
        return json.loads(message.content)
    return None


def _decided_text(decision: dict) -> str:
    return DECIDED[decision["decision"]].format(**decision)


def _untold_decision(messages: list[BaseMessage]) -> str | None:
    """The last refund decision as a fixed text, if no answer came after it."""
    for m in reversed(messages):
        if _is_answer(m):
            return None
        if decision := _decision(m):
            return _decided_text(decision)
    return None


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
    kwargs = {"autocommit": True, "prepare_threshold": 0, "row_factory": dict_row}
    # check: test a connection before using it. A hosted database that went to sleep has closed them all.
    pool = ConnectionPool(url, kwargs=kwargs, check=ConnectionPool.check_connection, open=True)
    checkpointer = PostgresSaver(pool)
    checkpointer.setup()  # creates the checkpoint tables if they don't exist yet; safe to run every time
    return checkpointer
