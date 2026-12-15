"""HTTP API around the agent. The agent loop is unchanged; this is just a second way in, next to cli.py.

Run:  uv run uvicorn shopassist.api:app --reload
Docs: http://127.0.0.1:8000/docs
"""

import logging
import threading
import uuid
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Annotated, Any

from fastapi import Depends, FastAPI, Header, HTTPException
from pydantic import BaseModel, Field

from shopassist.agents import AgentConfigError, AgentError, BaseAgent, create_agent
from shopassist.db import get_session
from shopassist.logging_setup import setup_logging
from shopassist.models import Customer

# Uvicorn sets up only its own loggers (the access log), so switch ours on when the app loads.
setup_logging()
log = logging.getLogger(__name__)

app = FastAPI(title="ShopAssist API", version="0.2.0")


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
    reply: str
    tool_calls: list[ToolCallOut]
    usage: UsageOut


# ---------------------------------------------------------------- conversation memory
@dataclass
class Conversation:
    customer_id: int  # the owner: nobody else may read or continue it
    agent: BaseAgent  # holds the history
    lock: threading.Lock = field(default_factory=threading.Lock)  # one message at a time


class ConversationStore:
    """Conversations kept in this process's memory.

    Known limits, fixed on day 3 by LangGraph's Postgres checkpointer:
    - a restart forgets every conversation
    - several server processes don't share memory
    - nothing is ever removed, so memory grows with the number of conversations
    """

    def __init__(self, agent_factory: Callable[[int], BaseAgent] = create_agent):
        self.agent_factory = agent_factory
        self._items: dict[str, Conversation] = {}

    def get(self, conversation_id: str, customer_id: int) -> Conversation | None:
        conversation = self._items.get(conversation_id)
        if conversation is None or conversation.customer_id != customer_id:
            return None
        return conversation

    def new(self, customer_id: int) -> Conversation:
        """Create a conversation without saving it yet."""
        return Conversation(customer_id, self.agent_factory(customer_id))

    def save(self, conversation: Conversation) -> str:
        conversation_id = uuid.uuid4().hex
        self._items[conversation_id] = conversation
        return conversation_id

    def count(self) -> int:
        return len(self._items)


_store = ConversationStore()


def get_store() -> ConversationStore:
    return _store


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
    store: Annotated[ConversationStore, Depends(get_store)],
) -> ChatResponse:
    conversation_id = request.conversation_id
    if conversation_id:
        conversation = store.get(conversation_id, customer_id)
        if conversation is None:
            # Same answer whether it doesn't exist or belongs to someone else.
            raise HTTPException(status_code=404, detail="Conversation not found")
    else:
        try:
            conversation = store.new(customer_id)
        except AgentConfigError as e:
            log.error("Agent is misconfigured: %s", e)
            raise HTTPException(status_code=500, detail="The assistant is not configured correctly") from None

    if not conversation.lock.acquire(blocking=False):
        raise HTTPException(status_code=409, detail="Still answering your previous message. Try again shortly.")
    try:
        result = conversation.agent.chat(request.message)
    except AgentConfigError as e:
        log.error("Agent is misconfigured: %s", e)
        raise HTTPException(status_code=500, detail="The assistant is not configured correctly") from None
    except AgentError as e:
        # The agent already dropped the failed turn, so the client can simply retry.
        raise HTTPException(status_code=503, detail=str(e)) from None
    finally:
        conversation.lock.release()

    if conversation_id is None:
        conversation_id = store.save(conversation)  # only after the first answer succeeded
        log.info("Customer %s started conversation %s (%d in memory)", customer_id, conversation_id, store.count())
    else:
        log.info("Customer %s continued conversation %s", customer_id, conversation_id)

    return ChatResponse(
        conversation_id=conversation_id,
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
