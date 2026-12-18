"""Chat page in the browser. A thin layer over the /chat API: no agent or database code here.

Run (with the API running too):  uv run streamlit run src/shopassist/ui.py

Streamlit re-runs this whole script on every click or message. Anything that must survive
between runs (the chat so far, the conversation id) lives in st.session_state.
"""

import streamlit as st

from shopassist.chat_client import ChatClientError, ChatReply, make_client, send_message
from shopassist.config import get_settings

st.set_page_config(page_title="ShopAssist", page_icon="🛒")


def start_new_conversation() -> None:
    st.session_state.messages = []  # [{"role": "user" | "assistant", "content": str, "reply": ChatReply | None}]
    st.session_state.conversation_id = None


if "messages" not in st.session_state:
    start_new_conversation()


def show_details(reply: ChatReply) -> None:
    """What happened behind the answer: handy for demos and for learning how the agent works."""
    tools = ", ".join(c["name"] for c in reply.tool_calls) or "none"
    with st.expander(f"Tools used: {tools}"):
        for call in reply.tool_calls:
            st.code(f"{call['name']}({call['input']})", language="python")
        st.caption(f"Tokens: {reply.input_tokens} in, {reply.output_tokens} out")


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

if prompt := st.chat_input("Ask about products, your orders, returns or shipping", max_chars=2000):
    st.session_state.messages.append({"role": "user", "content": prompt, "reply": None})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        try:
            # A new connection per message: a kept-open one goes stale when the API restarts, and the
            # next message would fail. The cost is tiny next to the seconds the model takes.
            s = get_settings()
            with st.spinner("Thinking..."), make_client(s.api_url, s.page_timeout_seconds) as client:
                reply = send_message(client, int(customer_id), prompt, st.session_state.conversation_id)
        except ChatClientError as e:
            st.error(str(e))
            if e.conversation_lost:
                start_new_conversation()
            else:
                st.session_state.messages.pop()  # not answered: let the user send it again
        else:
            st.session_state.conversation_id = reply.conversation_id
            st.markdown(reply.reply)
            show_details(reply)
            st.session_state.messages.append({"role": "assistant", "content": reply.reply, "reply": reply})
