"""Chat page in the browser. A thin layer over the chat API: no agent or database code here.

Run (with the API running too):  uv run streamlit run src/shopassist/ui.py

Streamlit re-runs this whole script on every click or message. Anything that must survive
between runs (the chat so far, the conversation id) lives in st.session_state.
"""

import logging
from collections.abc import Iterator
from itertools import chain

import streamlit as st

from shopassist.chat_client import ChatClientError, ChatReply, fetch_conversation, make_client, stream_message
from shopassist.config import get_settings
from shopassist.logging_setup import setup_logging

setup_logging()  # runs again on every re-run, which is harmless: only the first call adds the printer
log = logging.getLogger("shopassist.ui")  # not __name__: Streamlit runs this file as "__main__"

CHECK_EVERY_SECONDS = 5  # how often to ask whether a refund has been decided

st.set_page_config(page_title="ShopAssist", page_icon="🛒")


def start_new_conversation() -> None:
    st.session_state.messages = []  # [{"role": "user" | "assistant", "content": str, "reply": ChatReply | None}]
    st.session_state.conversation_id = None
    st.session_state.waiting = False  # paused until our team decides on a refund


if "waiting" not in st.session_state:
    start_new_conversation()

log.debug(
    "Script runs from the top: %d message(s) on the page, conversation %s",
    len(st.session_state.messages),
    st.session_state.conversation_id or "(new)",
)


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
        elif kind == "token":
            yield value
        elif kind == "done":
            st.session_state.messages.append({"role": "assistant", "content": value.reply, "reply": value})


@st.fragment(run_every=CHECK_EVERY_SECONDS)
def wait_for_decision(customer_id: int) -> None:
    """Ask the API for the answer. Streamlit re-runs only this function every few seconds, not the whole page."""
    st.info("Waiting for our team to decide on your refund. The answer will appear here.", icon="⏳")
    s = get_settings()
    try:
        with make_client(s.api_url, s.page_timeout_seconds) as client:
            saved = fetch_conversation(client, customer_id, st.session_state.conversation_id)
    except ChatClientError as e:
        if not e.conversation_lost:
            log.warning("Couldn't check for a decision, trying again: %s", e)
            return
        start_new_conversation()
    else:
        if saved.status != "ready":
            return
        log.info("The refund was decided: showing the answer")
        st.session_state.waiting = False
        st.session_state.messages.append({"role": "assistant", "content": saved.messages[-1]["text"], "reply": None})
    st.rerun()  # the whole page: show the answer and unlock the input


# ---------------------------------------------------------------- sidebar
with st.sidebar:
    st.header("ShopAssist")
    customer_id = st.number_input(
        "Customer ID",
        min_value=1,
        step=1,
        help="DEV ONLY: stands in for a login. Seeded customers are 1 and 2.",
        on_change=start_new_conversation,  # a conversation belongs to one customer
    )
    st.button("New conversation", on_click=start_new_conversation, width="stretch")
    st.caption(f"API: {get_settings().api_url}")
    st.caption("Try: *Where is my order #1042?* · *Wireless headphones under $100* · *Can I return opened earbuds?*")

# ---------------------------------------------------------------- chat
st.title("🛒 ShopAssist")

for m in st.session_state.messages:
    with st.chat_message(m["role"]):
        st.markdown(m["content"])
        if m["reply"]:
            show_details(m["reply"])

if st.session_state.waiting:
    wait_for_decision(int(customer_id))

if prompt := st.chat_input(
    "Ask about products, your orders, returns or shipping", max_chars=2000, disabled=st.session_state.waiting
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
        else:
            reply = st.session_state.messages[-1]["reply"]
            log.debug("Replacing the streamed text with the final answer (%d chars)", len(reply.reply))
            answer.markdown(reply.reply)  # the final answer, without any "Let me look that up" before it
            show_details(reply)
            if reply.waiting_for_approval:
                st.session_state.waiting = True
                st.rerun()  # the input is already on the page: draw it again, locked
