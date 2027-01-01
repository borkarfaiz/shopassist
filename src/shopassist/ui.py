"""Chat page in the browser. A thin layer over the chat API: no agent or database code here.

Run (with the API running too):  uv run streamlit run src/shopassist/ui.py

Streamlit re-runs this whole script on every click or message. Anything that must survive
between runs (the chat so far, the conversation id) lives in st.session_state.

A browser refresh empties st.session_state too, but not the URL. So the customer and the conversation id
are also kept there, and the API still has the messages.
"""

import logging
from collections.abc import Iterator
from itertools import chain

import httpx
import streamlit as st

from shopassist.chat_client import (
    ChatClientError,
    ChatReply,
    Conversation,
    api_awake,
    fetch_conversation,
    make_client,
    stream_message,
    wait_until_awake,
    wake_api,
)
from shopassist.config import get_settings
from shopassist.demo import DEMO_CUSTOMERS
from shopassist.logging_setup import setup_logging

setup_logging()  # runs again on every re-run, which is harmless: only the first call adds the printer
log = logging.getLogger("shopassist.ui")  # not __name__: Streamlit runs this file as "__main__"

CHECK_EVERY_SECONDS = 5  # how often to ask whether an answer we wait for is there

st.set_page_config(page_title="ShopAssist", page_icon="🛒")


def start_new_conversation() -> None:
    st.session_state.messages = []  # [{"role": "user" | "assistant", "content": str, "reply": ChatReply | None}]
    st.session_state.conversation_id = None
    st.session_state.status = "ready"  # or "waiting_for_approval" (a refund) or "answering", as in the API
    st.query_params.pop("conversation", None)


def wait_for_api(client: httpx.Client) -> None:
    """Online, the API sleeps when nobody uses it. Say so while it starts, instead of showing an error."""
    if not api_awake(client):
        with st.spinner("Waking up the demo server. This takes about a minute..."):
            wait_until_awake(client, get_settings().page_timeout_seconds)


def show_saved(saved: Conversation) -> None:
    """Show the conversation as the API has it. It only saves the text, so "Tools used" is gone."""
    st.session_state.messages = [{"role": m["role"], "content": m["text"], "reply": None} for m in saved.messages]
    st.session_state.status = saved.status


def add_new_answers(saved: Conversation) -> bool:
    """Add the answers to the last message that aren't on the page yet. True if there were any.

    Adding keeps what is on the page and not saved: "Tools used" and the waiting text.
    """

    def since_last_question(messages: list[dict], key: str) -> list[str]:
        start = max((i for i, m in enumerate(messages) if m["role"] == "user"), default=-1)
        return [m[key] for m in messages[start + 1 :]]

    shown = since_last_question(st.session_state.messages, "content")
    new = [text for text in since_last_question(saved.messages, "text") if text not in shown]
    st.session_state.messages += [{"role": "assistant", "content": text, "reply": None} for text in new]
    return bool(new)


def check_after_error(customer_id: int) -> None:
    """We may have stopped listening while the API went on, and it may now wait for a refund decision."""
    if st.session_state.conversation_id is None:
        return
    s = get_settings()
    try:
        with make_client(s.api_url, s.page_timeout_seconds) as client:
            saved = fetch_conversation(client, customer_id, st.session_state.conversation_id)
    except ChatClientError as e:
        log.warning("Couldn't check the conversation after an error: %s", e)
        return
    if saved.status != "ready":
        show_saved(saved)
    if saved.status == "waiting_for_approval":
        st.rerun()  # the input is already on the page: draw it again, locked


def open_page(customer_id: int) -> None:
    """A new session: continue the conversation in the URL (the page was refreshed), or start a new one."""
    conversation_id = st.query_params.get("conversation")
    if conversation_id is None:
        start_new_conversation()
        return
    s = get_settings()
    try:
        with make_client(s.api_url, s.page_timeout_seconds) as client:
            wait_for_api(client)
            saved = fetch_conversation(client, customer_id, conversation_id)
    except ChatClientError as e:
        log.warning("Couldn't load conversation %s: %s", conversation_id, e)
        if e.conversation_lost:
            start_new_conversation()
            st.warning(str(e))
            return
        # E.g. the API is down. Nothing is in session_state yet, so the next run tries again.
        st.error(str(e))
        st.button("Try again")
        st.stop()
    log.info("Loaded conversation %s: %d message(s), %s", conversation_id, len(saved.messages), saved.status)
    st.session_state.conversation_id = conversation_id
    show_saved(saved)


def show_details(reply: ChatReply) -> None:
    """What happened behind the answer: handy for demos and for learning how the agent works."""
    tools = ", ".join(c["name"] for c in reply.tool_calls) or "none"
    with st.expander(f"Tools used: {tools}"):
        for call in reply.tool_calls:
            st.code(f"{call['name']}({call['input']})", language="python")
        st.caption(f"Tokens: {reply.input_tokens} in, {reply.output_tokens} out")


def answer_text(events: Iterator[tuple[str, str | ChatReply]]) -> Iterator[str]:
    """Pass on the pieces of text to show, and put the rest in session_state as it arrives."""
    for kind, value in events:
        if kind == "conversation":
            # Saved before there is any text: if we stop waiting now, the next message still continues this chat.
            st.session_state.conversation_id = value
            st.query_params["conversation"] = value  # for a refresh, also one halfway through the answer
        elif kind == "token":
            yield value
        elif kind == "done":
            st.session_state.messages.append({"role": "assistant", "content": value.reply, "reply": value})


@st.fragment(run_every=CHECK_EVERY_SECONDS)
def wait_for_answer(customer_id: int) -> None:
    """Ask the API for the answer. Streamlit re-runs only this function every few seconds, not the whole page."""
    status = st.session_state.status
    if status == "waiting_for_approval":
        st.info("Waiting for our team to decide on your refund. The answer will appear here.", icon="⏳")
    else:  # the page was refreshed before the answer was complete
        st.info("Still working on your last message. The answer will appear here.", icon="⏳")
    s = get_settings()
    try:
        with make_client(s.api_url, s.page_timeout_seconds) as client:
            saved = fetch_conversation(client, customer_id, st.session_state.conversation_id)
    except ChatClientError as e:
        if not e.conversation_lost:
            log.warning("Couldn't check for an answer, trying again: %s", e)
            return
        start_new_conversation()
    else:
        if saved.status == "answering":
            return  # nothing new
        # A decision can be followed by the next refund: still waiting, but with a new answer.
        new = add_new_answers(saved) if status == "waiting_for_approval" else False
        if saved.status == status and not new:
            return
        log.info("The conversation went from %s to %s", status, saved.status)
        if status == "waiting_for_approval":
            st.session_state.status = saved.status
        else:
            show_saved(saved)
    st.rerun()  # the whole page: show the answer, and lock or unlock the input


# ---------------------------------------------------------------- sidebar
with st.sidebar:
    st.header("ShopAssist")
    customer_id = st.selectbox(
        "Demo customer",
        list(DEMO_CUSTOMERS),
        format_func=DEMO_CUSTOMERS.get,
        key="customer",
        bind="query-params",  # Streamlit keeps it in the URL (?customer=Priya+Nair), except the first one
        help="There is no login: pick a fictional customer. Each has their own orders.",
        on_change=start_new_conversation,  # a conversation belongs to one customer
    )
    st.button("New conversation", on_click=start_new_conversation, width="stretch")
    st.caption(
        "Try: *Where are my recent orders?* · *Wireless headphones under $100* · *Can I return opened earbuds?*"
    )

# ---------------------------------------------------------------- chat
st.title("🛒 ShopAssist")

if "status" not in st.session_state:
    wake_api(get_settings().api_url, get_settings().page_timeout_seconds)
    open_page(int(customer_id))

log.debug(
    "Script runs from the top: %d message(s) on the page, conversation %s",
    len(st.session_state.messages),
    st.session_state.conversation_id or "(new)",
)

for m in st.session_state.messages:
    with st.chat_message(m["role"]):
        st.markdown(m["content"])
        if m["reply"]:
            show_details(m["reply"])

if prompt := st.chat_input(
    "Ask about products, your orders, returns or shipping",
    max_chars=2000,
    # Not while "answering": if the API crashed halfway, only a new message gets the conversation going again.
    disabled=st.session_state.status == "waiting_for_approval",
):
    st.session_state.messages.append({"role": "user", "content": prompt, "reply": None})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        answer = st.empty()
        try:
            # A new connection per message: a kept-open one goes stale when the API restarts, and the
            # next message would fail. The cost is tiny next to the seconds the model takes.
            s = get_settings()
            with make_client(s.api_url, s.page_timeout_seconds) as client, answer.container():
                wait_for_api(client)
                text = answer_text(stream_message(client, int(customer_id), prompt, st.session_state.conversation_id))
                with st.spinner("Thinking..."):
                    first = next(text, "")  # nothing to show until the model starts writing the answer
                st.write_stream(chain([first], text))
        except ChatClientError as e:
            log.warning("Showing an error: %s", e)
            answer.empty()  # don't leave half an answer on the page
            st.error(str(e))
            if e.conversation_lost:
                start_new_conversation()
            else:
                st.session_state.messages.pop()  # not answered: let the user send it again
                check_after_error(int(customer_id))
        else:
            reply = st.session_state.messages[-1]["reply"]
            log.debug("Replacing the streamed text with the final answer (%d chars)", len(reply.reply))
            answer.markdown(reply.reply)  # the final answer, without any "Let me look that up" before it
            show_details(reply)
            st.session_state.status = "waiting_for_approval" if reply.waiting_for_approval else "ready"
            if reply.waiting_for_approval:
                st.rerun()  # the input is already on the page: draw it again, locked

if st.session_state.status != "ready":
    wait_for_answer(int(customer_id))
