"""HTTP API around the agent (the LangGraph version in graph.py). A second way in, next to cli.py.

Run:  uv run uvicorn shopassist.api:app --reload
Docs: http://127.0.0.1:8000/docs
"""

import logging
import uuid
from functools import lru_cache
from typing import Annotated, Any

from fastapi import Depends, FastAPI, Header, HTTPException
from pydantic import BaseModel, Field

from shopassist.agents import AgentConfigError, AgentError
from shopassist.db import get_session
from shopassist.graph import (
    ConversationBusy,
    ConversationNotFound,
    ShopAssistant,
    build_chat_model,
    postgres_checkpointer,
)
from shopassist.logging_setup import setup_logging
from shopassist.models import Customer

# Uvicorn sets up only its own loggers (the access log), so switch ours on when the app loads.
setup_logging()
log = logging.getLogger(__name__)

app = FastAPI(title="ShopAssist API", version="0.3.0")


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
    tool_calls: list[ToolCallOut]
    usage: UsageOut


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
def current_customer_id(x_customer_id: Annotated[int, Header(description="DEV ONLY: stands in for login")]) -> int:
    # DEV ONLY: this trusts a header that any client can set. Before going public, read the
    # customer from a verified login token (JWT) instead. Planned for Phase 2.
    with get_session() as s:
        if s.get(Customer, x_customer_id) is None:
            raise HTTPException(status_code=401, detail="Unknown customer")
    return x_customer_id


# ---------------------------------------------------------------- endpoints
# Plain `def`, not `async def`: the agent and the database calls block, so FastAPI runs each
# request in a worker thread and other requests keep being served meanwhile.
@app.post("/chat", response_model=ChatResponse)
def chat(
    request: ChatRequest,
    customer_id: Annotated[int, Depends(current_customer_id)],
    assistant: Annotated[ShopAssistant, Depends(get_assistant)],
) -> ChatResponse:
    conversation_id = request.conversation_id
    if conversation_id is None:
        conversation_id = uuid.uuid4().hex
    elif assistant.owner(conversation_id) != customer_id:
        # Same answer whether it doesn't exist or belongs to someone else.
        raise HTTPException(status_code=404, detail="Conversation not found")

    try:
        result = assistant.chat(conversation_id, customer_id, request.message)
    except ConversationNotFound:
        raise HTTPException(status_code=404, detail="Conversation not found") from None
    except ConversationBusy as e:
        raise HTTPException(status_code=409, detail=str(e)) from None
    except AgentConfigError as e:
        log.error("Agent is misconfigured: %s", e)
        raise HTTPException(status_code=500, detail="The assistant is not configured correctly") from None
    except AgentError as e:
        # The assistant already dropped the failed turn, so the client can simply retry.
        raise HTTPException(status_code=503, detail=str(e)) from None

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
        tool_calls=[ToolCallOut(name=c.name, input=c.input) for c in result.tool_calls],
        usage=UsageOut(
            api_calls=result.usage.api_calls,
            input_tokens=result.usage.input_tokens,
            output_tokens=result.usage.output_tokens,
        ),
    )


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}
