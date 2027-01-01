"""HTTP API around the agent (the LangGraph version in graph.py). A second way in, next to cli.py.

Run:  uv run uvicorn shopassist.api:app --reload
Docs: http://127.0.0.1:8000/docs
"""

import json
import logging
import queue
import secrets
import threading
import uuid
from collections.abc import Iterator
from datetime import date, datetime
from decimal import Decimal
from functools import lru_cache
from typing import Annotated, Any, Literal

from fastapi import Depends, FastAPI, Header, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from shopassist.agents import AgentConfigError, AgentError, AgentResult, ModelLimitReached
from shopassist.alerts import count_refusal
from shopassist.config import get_settings
from shopassist.demo import DEMO_CUSTOMERS
from shopassist.graph import (
    ConversationBusy,
    ConversationNotFound,
    ConversationStatus,
    NotWaitingForDecision,
    ShopAssistant,
    WaitingForApproval,
    build_chat_model,
    postgres_checkpointer,
)
from shopassist.limits import MessageLimitReached, count_message
from shopassist.logging_setup import setup_logging
from shopassist.refunds import RefundAlreadyDecided, Status, decide_refund, list_refunds
from shopassist.seed import refresh_demo_dates

# Uvicorn sets up only its own loggers (the access log), so switch ours on when the app loads.
setup_logging()
log = logging.getLogger(__name__)

app = FastAPI(title="ShopAssist API", version="0.4.0")


# ---------------------------------------------------------------- request and response shapes
class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=2000)
    conversation_id: str | None = Field(default=None, description="Leave empty to start a new conversation")


class ToolCallOut(BaseModel):
    name: str
    input: dict[str, Any]


class UsageOut(BaseModel):
    api_calls: int
    input_tokens: int
    output_tokens: int


class ChatResponse(BaseModel):
    conversation_id: str
    agent: str = Field(description="Which specialist answered: product, order or returns")
    reply: str
    waiting_for_approval: bool = Field(description="Paused until our team decides on a refund. Takes no messages")
    tool_calls: list[ToolCallOut]
    usage: UsageOut


class MessageOut(BaseModel):
    role: Literal["user", "assistant"]
    text: str


class ConversationOut(BaseModel):
    conversation_id: str
    status: ConversationStatus
    messages: list[MessageOut]


class ApprovalOut(BaseModel):
    """What a person needs to know to decide."""

    id: int
    status: Status
    order_id: int
    customer_id: int
    customer_name: str
    items: list[str]
    amount: Decimal
    reason: str = Field(description="Written down by the agent from what the customer said. Don't treat it as fact")
    delivered_on: date
    requested_at: datetime
    decided_at: datetime | None


class DecisionIn(BaseModel):
    decision: Literal["approved", "rejected"]


class DecisionOut(BaseModel):
    id: int
    status: Status
    conversation: Literal["answered", "waiting_again", "not_waiting", "not_told"] = Field(
        description="answered: the customer's chat has the outcome. waiting_again: it has the outcome, and now waits "
        "for a decision on another refund. not_waiting: nothing to tell, e.g. it was already "
        "told. not_told: the decision is saved, but telling the customer failed. Send the same decision again"
    )


# ---------------------------------------------------------------- the agent
@lru_cache
def get_assistant() -> ShopAssistant:
    """One assistant for the whole app, created on the first request.

    Conversations are saved in Postgres by the checkpointer, so they survive a restart and every
    API process sees the same ones (the in-memory store from day 2 could do neither).
    """
    try:
        return ShopAssistant(build_chat_model(), postgres_checkpointer())
    except AgentConfigError as e:
        log.error("Agent is misconfigured: %s", e)
        raise HTTPException(status_code=500, detail="The assistant is not configured correctly") from None


# ---------------------------------------------------------------- who is asking
def current_customer_id(
    x_customer_id: Annotated[int, Header(description="A demo customer: there is no login")],
) -> int:
    # This trusts a header that any client can set, so it only accepts the fictional demo accounts (demo.py).
    # A store with real customers would read the customer from a verified login token (JWT). Planned for Phase 2.
    if x_customer_id not in DEMO_CUSTOMERS:
        raise HTTPException(status_code=401, detail="Unknown customer")
    return x_customer_id


def require_staff(
    x_staff_key: Annotated[str, Header(description="STAFF_KEY from .env. DEV ONLY: no staff login")],
) -> None:
    # A secret, not just an id like X-Customer-Id: otherwise customers could approve their own refunds.
    # DEV ONLY all the same: one shared key can't say WHO decided. A real login would.
    key = get_settings().staff_key
    if key is None or not key.get_secret_value():
        raise HTTPException(status_code=403, detail="Staff access is off: STAFF_KEY is not set")
    # compare_digest takes equally long for every wrong key, so the time doesn't give the key away.
    if not secrets.compare_digest(x_staff_key.encode(), key.get_secret_value().encode()):
        raise HTTPException(status_code=401, detail="Wrong staff key")


# ---------------------------------------------------------------- shared by /chat and /chat/stream
def _conversation_id(request: ChatRequest, customer_id: int, assistant: ShopAssistant) -> str:
    """The conversation to use: a new id, or the one in the request if it belongs to this customer."""
    if request.conversation_id is None:
        return uuid.uuid4().hex
    if assistant.owner(request.conversation_id) != customer_id:
        # Same answer whether it doesn't exist or belongs to someone else.
        raise HTTPException(status_code=404, detail="Conversation not found")
    return request.conversation_id


def _accept_message() -> None:
    """For each new message, once we know it is this customer's to send and before the model is called."""
    refresh_demo_dates()
    try:
        count_message()
    except MessageLimitReached as e:
        log.warning("Refused a message: %s", e)
        count_refusal("own")
        raise HTTPException(status_code=429, detail=str(e), headers={"Retry-After": str(e.retry_after)}) from None


def _http_error(e: Exception) -> HTTPException:
    """What the client is told when answering fails."""
    if isinstance(e, ConversationNotFound):
        return HTTPException(status_code=404, detail="Conversation not found")
    if isinstance(e, ConversationBusy | WaitingForApproval):
        return HTTPException(status_code=409, detail=str(e))
    if isinstance(e, AgentConfigError):
        log.error("Agent is misconfigured: %s", e)
        return HTTPException(status_code=500, detail="The assistant is not configured correctly")
    if isinstance(e, ModelLimitReached):
        count_refusal("model")
    if isinstance(e, AgentError):
        # The assistant already dropped the failed turn, so the client can simply retry.
        return HTTPException(status_code=503, detail=str(e))
    log.error("Unexpected error while answering", exc_info=e)
    return HTTPException(status_code=500, detail="Something went wrong. Try again.")


def _chat_response(request: ChatRequest, customer_id: int, conversation_id: str, result: AgentResult) -> ChatResponse:
    log.info(
        "Customer %s %s conversation %s",
        customer_id,
        "started" if request.conversation_id is None else "continued",
        conversation_id,
    )
    return ChatResponse(
        conversation_id=conversation_id,
        agent=result.agent,
        reply=result.text,
        waiting_for_approval=result.waiting_for_approval,
        tool_calls=[ToolCallOut(name=c.name, input=c.input) for c in result.tool_calls],
        usage=UsageOut(
            api_calls=result.usage.api_calls,
            input_tokens=result.usage.input_tokens,
            output_tokens=result.usage.output_tokens,
        ),
    )


# ---------------------------------------------------------------- endpoints
# Plain `def`, not `async def`: the agent and the database calls block, so FastAPI runs each
# request in a worker thread and other requests keep being served meanwhile.
@app.post("/chat", response_model=ChatResponse)
def chat(
    request: ChatRequest,
    customer_id: Annotated[int, Depends(current_customer_id)],
    assistant: Annotated[ShopAssistant, Depends(get_assistant)],
) -> ChatResponse:
    """The whole answer in one response."""
    conversation_id = _conversation_id(request, customer_id, assistant)
    _accept_message()
    try:
        result = assistant.chat(conversation_id, customer_id, request.message)
    except (ConversationNotFound, AgentError) as e:
        raise _http_error(e) from None
    return _chat_response(request, customer_id, conversation_id, result)


@app.post("/chat/stream")
def chat_stream(
    request: ChatRequest,
    customer_id: Annotated[int, Depends(current_customer_id)],
    assistant: Annotated[ShopAssistant, Depends(get_assistant)],
) -> StreamingResponse:
    """The same answer as /chat, sent while it is being written, as server-sent events:

    - `conversation` {conversation_id}: first, before the model is called, so a client that gives up waiting knows it
    - `token` {text}: a piece of the answer, many times
    - `done`: the same body as /chat, with the complete answer
    - `error` {status, detail, conversation_lost}: instead of `done`. The HTTP status was already sent as 200 by then
    """
    conversation_id = _conversation_id(request, customer_id, assistant)  # a wrong id is still a normal 404
    _accept_message()  # and so is the message limit: 429
    events: queue.SimpleQueue[tuple[str, dict]] = queue.SimpleQueue()

    def send_token(text: str) -> None:
        events.put(("token", {"text": text}))

    def answer() -> None:
        log.debug("Answer thread started")
        try:
            result = assistant.chat(conversation_id, customer_id, request.message, on_token=send_token)
            body = _chat_response(request, customer_id, conversation_id, result).model_dump()
        except Exception as e:
            error = _http_error(e)
            # If the first message fails, the assistant forgets the conversation, so the client must drop the id.
            lost = request.conversation_id is None or error.status_code == 404
            events.put(("error", {"status": error.status_code, "detail": error.detail, "conversation_lost": lost}))
        else:
            events.put(("done", body))
        log.debug("Answer thread finished")

    def stream() -> Iterator[str]:
        yield _sse("conversation", {"conversation_id": conversation_id})
        while True:
            event, data = events.get()
            yield _sse(event, data)
            if event in ("done", "error"):
                return

    # The answer gets its own thread, and the response only reads from the queue. If the client disconnects,
    # the response stops but the thread still finishes, so the answer is saved and the lock is released.
    threading.Thread(target=answer, name=f"answer-{conversation_id}").start()
    # no-cache and X-Accel-Buffering tell proxies such as nginx to pass each piece on immediately.
    headers = {"Cache-Control": "no-cache", "X-Accel-Buffering": "no"}
    return StreamingResponse(stream(), media_type="text/event-stream", headers=headers)


def _sse(event: str, data: dict) -> str:
    """One server-sent event. JSON keeps the data on one line, because a line break would end the field."""
    return f"event: {event}\ndata: {json.dumps(data)}\n\n"


@app.get("/conversations/{conversation_id}", response_model=ConversationOut)
def conversation(
    conversation_id: str,
    customer_id: Annotated[int, Depends(current_customer_id)],
    assistant: Annotated[ShopAssistant, Depends(get_assistant)],
) -> ConversationOut:
    """A saved conversation. The page asks for it while a refund waits, to show the answer once it is there."""
    if assistant.owner(conversation_id) != customer_id:
        raise HTTPException(status_code=404, detail="Conversation not found")
    # Status first: if it says "ready", the answer is certainly in the messages read after it.
    status = assistant.status(conversation_id)
    messages = [MessageOut(role=role, text=text) for role, text in assistant.messages(conversation_id)]
    return ConversationOut(conversation_id=conversation_id, status=status, messages=messages)


# ---------------------------------------------------------------- staff only
@app.get("/approvals", dependencies=[Depends(require_staff)])
def approvals(status: Status = "pending") -> list[ApprovalOut]:
    """Refund requests, oldest first."""
    return [
        ApprovalOut(
            id=r.id,
            status=r.status,
            order_id=r.order_id,
            customer_id=r.order.customer_id,
            customer_name=r.order.customer.name,
            items=[f"{i.quantity} x {i.product.name}" for i in r.order.items],
            amount=r.amount,
            reason=r.reason,
            delivered_on=r.order.delivered_at.date(),
            requested_at=r.created_at,
            decided_at=r.decided_at,
        )
        for r in list_refunds(status)
    ]


@app.post("/approvals/{refund_id}", dependencies=[Depends(require_staff)])
def decide(
    refund_id: int, request: DecisionIn, assistant: Annotated[ShopAssistant, Depends(get_assistant)]
) -> DecisionOut:
    """Approve or reject a refund, then continue the customer's conversation. Answers once the customer is told.

    Two steps that can't be one transaction: the decision is saved first and is final. If the second step fails,
    sending the same decision again repeats only that step.
    """
    try:
        conversation_id = decide_refund(refund_id, approved=request.decision == "approved").conversation_id
    except LookupError as e:
        raise HTTPException(status_code=404, detail=str(e)) from None
    except RefundAlreadyDecided as e:
        if e.refund.status != request.decision:
            raise HTTPException(status_code=409, detail=str(e)) from None
        conversation_id = e.refund.conversation_id

    outcome = "answered"
    try:
        if assistant.continue_after_decision(conversation_id).waiting_for_approval:
            outcome = "waiting_again"
    except NotWaitingForDecision:
        outcome = "not_waiting"
    except Exception as e:  # the decision is saved, so this isn't a failed request
        log.error("Refund %s is decided, but its conversation could not continue", refund_id, exc_info=e)
        outcome = "not_told"
    return DecisionOut(id=refund_id, status=request.decision, conversation=outcome)


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}
