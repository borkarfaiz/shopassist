"""Calls the /chat API. Used by the Streamlit page (ui.py), kept separate so it can be tested.

The page never talks to the agent or the database directly: the API does the customer check
and keeps the conversation, so the page stays the same when the backend changes (LangGraph, day 3).
"""

from dataclasses import dataclass
from typing import Any

import httpx


class ChatClientError(Exception):
    """Something the page should show to the user instead of a reply."""

    def __init__(self, message: str, conversation_lost: bool = False):
        super().__init__(message)
        # True when the API doesn't know the conversation (e.g. it was deleted): start a new one.
        self.conversation_lost = conversation_lost


@dataclass
class ChatReply:
    conversation_id: str
    reply: str
    tool_calls: list[dict[str, Any]]
    input_tokens: int
    output_tokens: int


def make_client(api_url: str, timeout: float) -> httpx.Client:
    """timeout: seconds to wait for an answer. One message can take several model calls and tool calls."""
    return httpx.Client(base_url=api_url, timeout=timeout)


def send_message(
    client: httpx.Client, customer_id: int, message: str, conversation_id: str | None = None
) -> ChatReply:
    try:
        r = client.post(
            "/chat",
            json={"message": message, "conversation_id": conversation_id},
            # DEV ONLY: stands in for a login, same as in api.py.
            headers={"X-Customer-Id": str(customer_id)},
        )
    except httpx.TimeoutException:
        raise ChatClientError("The assistant took too long to answer. Try again.") from None
    except httpx.TransportError:
        raise ChatClientError(f"Can't reach the API at {client.base_url}. Is the API running?") from None

    if r.status_code == 404:
        raise ChatClientError(
            "This conversation no longer exists. Starting a new one.",
            conversation_lost=True,
        )
    if r.is_error:
        raise ChatClientError(_detail(r))

    body = r.json()
    return ChatReply(
        conversation_id=body["conversation_id"],
        reply=body["reply"],
        tool_calls=body["tool_calls"],
        input_tokens=body["usage"]["input_tokens"],
        output_tokens=body["usage"]["output_tokens"],
    )


def _detail(r: httpx.Response) -> str:
    """The API's own message (FastAPI puts it in "detail"), or the status if there isn't one."""
    try:
        detail = r.json().get("detail")
    except ValueError:
        detail = None
    return detail if isinstance(detail, str) else f"The API answered with an error ({r.status_code})."
