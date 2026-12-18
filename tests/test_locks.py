"""One message at a time per conversation, across every process (API workers, CLI).

The lock lives in Postgres, so a second database connection here behaves exactly like a second process.
"""

import uuid

import pytest
from langgraph.checkpoint.memory import InMemorySaver

from shopassist.graph import ConversationBusy, ShopAssistant
from shopassist.locks import conversation_lock
from tests.fakes import ScriptedModel, answer


def test_only_one_holder_at_a_time():
    conversation_id = uuid.uuid4().hex
    with conversation_lock(conversation_id) as first, conversation_lock(conversation_id) as second:
        assert (first, second) == (True, False)
    with conversation_lock(conversation_id) as again:
        assert again  # released at the end of the block


def test_other_conversations_are_not_blocked():
    with conversation_lock(uuid.uuid4().hex) as a, conversation_lock(uuid.uuid4().hex) as b:
        assert a and b


def test_released_after_an_error():
    conversation_id = uuid.uuid4().hex
    with pytest.raises(RuntimeError), conversation_lock(conversation_id):
        raise RuntimeError("boom")
    with conversation_lock(conversation_id) as again:
        assert again


def test_busy_conversation_is_refused_and_its_history_stays_clean():
    model = ScriptedModel(replies=[answer("first"), answer("second")])
    assistant = ShopAssistant(model, InMemorySaver())
    conversation_id = uuid.uuid4().hex
    assistant.chat(conversation_id, customer_id=1, text="one")

    with conversation_lock(conversation_id), pytest.raises(ConversationBusy):  # another process is answering
        assistant.chat(conversation_id, customer_id=1, text="too early")
    assistant.chat(conversation_id, customer_id=1, text="two")

    assert [m.content for m in model.seen[-1][1:]] == ["one", "first", "two"]
