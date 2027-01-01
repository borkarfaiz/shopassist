"""Calls the chat API. Used by the Streamlit page (ui.py), kept separate so it can be tested.

The page never talks to the agent or the database directly: the API does the customer check
and keeps the conversation, so the page stays the same when the backend changes (LangGraph, day 3).
"""

import json
import logging
import threading
import time
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from typing import Any

import httpx

log = logging.getLogger(__name__)

# What a free host answers in the API's place while the API sleeps or starts. Our own /health never answers these.
ASLEEP = {502, 503, 504}
RETRY_SECONDS = 3  # the host may turn away the first calls, so keep calling
LONGEST_CALL_SECONDS = 30  # it may also keep a call waiting until the API is up: don't rely on one call


class ChatClientError(Exception):
    """Something the page should show to the user instead of a reply."""

    def __init__(self, message: str, conversation_lost: bool = False):
        super().__init__(message)
        # True when the API doesn't have the conversation (deleted, or its first message failed): start a new one.
        self.conversation_lost = conversation_lost


@dataclass
class ChatReply:
    conversation_id: str
    reply: str
    tool_calls: list[dict[str, Any]]
    input_tokens: int
    output_tokens: int
    waiting_for_approval: bool = False  # paused until our team decides on a refund: takes no messages until then


@dataclass
class Conversation:
    """A conversation as the API has it saved."""

    status: str  # ready | answering | waiting_for_approval
    messages: list[dict[str, str]]  # [{"role": "user" | "assistant", "text": str}]


def make_client(api_url: str, timeout: float) -> httpx.Client:
    """timeout: the longest silence to accept, in seconds. While text keeps arriving, an answer may take longer."""
    return httpx.Client(base_url=api_url, timeout=timeout)


def api_awake(client: httpx.Client, timeout: float = 3) -> bool:
    """Ask the API once. Not being reachable at all counts as awake: waiting won't help, and the next call says so."""
    try:
        return client.get("/health", timeout=timeout).status_code not in ASLEEP
    except httpx.TimeoutException:
        return False
    except httpx.TransportError:
        return True


def wait_until_awake(client: httpx.Client, give_up_after: float) -> None:
    """Call the API until it's up. A free host stops it when nobody uses it, and starting takes about a minute.

    It calls /health and not the chat itself: sending a message twice could also answer it twice.
    """
    begin = time.monotonic()
    while (left := give_up_after - (time.monotonic() - begin)) > 0:
        if api_awake(client, timeout=min(left, LONGEST_CALL_SECONDS)):
            log.info("The API is awake after %.0fs", time.monotonic() - begin)
            return
        time.sleep(RETRY_SECONDS)
    log.warning("The API didn't wake up within %.0fs", give_up_after)
    raise ChatClientError("The demo server didn't wake up. Wait a minute and try again.")


def wake_api(api_url: str, give_up_after: float) -> None:
    """Wake the API in the background: it starts when the page opens, not when the visitor sends the first message."""

    def call() -> None:
        try:
            with make_client(api_url, LONGEST_CALL_SECONDS) as client:
                wait_until_awake(client, give_up_after)
        except ChatClientError:
            pass  # already logged, and the page tries again when there is a message to send

    threading.Thread(target=call, name="wake-api", daemon=True).start()


def stream_message(
    client: httpx.Client, customer_id: int, message: str, conversation_id: str | None = None
) -> Iterator[tuple[str, Any]]:
    """Send a message and yield what happens, in order:

    - ("conversation", id): straight away. Remember it, so a retry after a timeout continues this conversation
    - ("token", text): a piece of the answer, many times
    - ("done", ChatReply): the complete answer

    Raises ChatClientError if anything goes wrong, also halfway through the answer.
    """
    started = False
    pieces = 0
    begin = time.perf_counter()
    log.info("Sending a message (%d chars) to conversation %s", len(message), conversation_id or "(new)")
    try:
        with client.stream(
            "POST",
            "/chat/stream",
            json={"message": message, "conversation_id": conversation_id},
            # DEV ONLY: stands in for a login, same as in api.py.
            headers={"X-Customer-Id": str(customer_id)},
        ) as r:
            if r.is_error:
                r.read()  # a streamed response's body isn't loaded until we ask for it
                raise _refused(r)
            for event, data in _events(r.iter_lines()):
                started = True
                seconds = time.perf_counter() - begin
                if event == "conversation":
                    log.info("%.2fs: got conversation id %s", seconds, data["conversation_id"])
                    yield "conversation", data["conversation_id"]
                elif event == "token":
                    pieces += 1
                    if pieces == 1:
                        log.info("%.2fs: first piece of text", seconds)
                    log.debug("%.2fs: piece %d: %r", seconds, pieces, data["text"])  # DEBUG only: customer details
                    yield "token", data["text"]
                elif event == "done":
                    log.info("%.2fs: done, %d piece(s) of text, answered by %s", seconds, pieces, data["agent"])
                    yield "done", _reply(data)
                    return
                elif event == "error":
                    log.warning("%.2fs: the API sent an error: %s", seconds, data["detail"])
                    raise ChatClientError(data["detail"], conversation_lost=data["conversation_lost"])
    except httpx.TimeoutException:
        raise ChatClientError("The assistant took too long to answer. Try again.") from None
    except httpx.TransportError:
        if not started:
            raise ChatClientError(f"Can't reach the API at {client.base_url}. Is the API running?") from None
    # The connection broke, or the stream ended without "done" (e.g. the API was stopped).
    raise ChatClientError("The connection was lost before the answer was complete. Try again.")


def fetch_conversation(client: httpx.Client, customer_id: int, conversation_id: str) -> Conversation:
    # The id comes from the page's address, which anyone can edit, and goes into a path: "../approvals" would
    # make the page's server call another endpoint. Our ids are only letters and digits.
    if not conversation_id.isalnum():
        raise ChatClientError("This conversation no longer exists. Starting a new one.", conversation_lost=True)
    try:
        r = client.get(f"/conversations/{conversation_id}", headers={"X-Customer-Id": str(customer_id)})
    except httpx.TransportError:  # includes timeouts
        raise ChatClientError(f"Can't reach the API at {client.base_url}. Is the API running?") from None
    if r.is_error:
        raise _refused(r)
    return Conversation(status=r.json()["status"], messages=r.json()["messages"])


def _events(lines: Iterable[str]) -> Iterator[tuple[str, dict[str, Any]]]:
    """Server-sent events: an "event:" line, a "data:" line with JSON, then an empty line."""
    event = ""
    for line in lines:
        if line.startswith("event: "):
            event = line.removeprefix("event: ")
        elif line.startswith("data: "):
            yield event, json.loads(line.removeprefix("data: "))


def _reply(body: dict[str, Any]) -> ChatReply:
    return ChatReply(
        conversation_id=body["conversation_id"],
        reply=body["reply"],
        tool_calls=body["tool_calls"],
        input_tokens=body["usage"]["input_tokens"],
        output_tokens=body["usage"]["output_tokens"],
        waiting_for_approval=body["waiting_for_approval"],
    )


def _refused(r: httpx.Response) -> ChatClientError:
    """The API said no before it started answering."""
    if r.status_code == 404:
        return ChatClientError("This conversation no longer exists. Starting a new one.", conversation_lost=True)
    return ChatClientError(_detail(r))


def _detail(r: httpx.Response) -> str:
    """The API's own message (FastAPI puts it in "detail"), or the status if there isn't one."""
    try:
        detail = r.json().get("detail")
    except ValueError:
        detail = None
    return detail if isinstance(detail, str) else f"The API answered with an error ({r.status_code})."
