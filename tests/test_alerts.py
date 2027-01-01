"""The email to the owner when messages are refused: after 5, then 10, 20, 40... and never in the visitor's way."""

import threading
from datetime import timedelta

import httpx
import pytest
from fastapi.testclient import TestClient
from langgraph.checkpoint.memory import InMemorySaver
from pydantic import SecretStr
from sqlalchemy import delete, update

from shopassist import alerts
from shopassist.agents import ModelLimitReached
from shopassist.api import app, get_assistant
from shopassist.config import get_settings
from shopassist.db import get_session
from shopassist.graph import ShopAssistant
from shopassist.limits import MessageLimitReached
from shopassist.models import RefusalCount
from tests.fakes import ScriptedModel, answer


@pytest.fixture
def emails(monkeypatch):
    """Alerts are on, and the emails land in this list. Set emails.status to make Resend refuse them."""

    class Inbox(list):
        status = 200

    inbox = Inbox()

    def post(url, headers, json, timeout):
        inbox.append(json)
        return httpx.Response(inbox.status, text="not allowed for owner@example.com")

    monkeypatch.setattr(alerts.httpx, "post", post)
    monkeypatch.setattr(get_settings(), "resend_api_key", SecretStr("re_test"))
    monkeypatch.setattr(get_settings(), "alert_email", "owner@example.com")
    with get_session() as s:
        s.execute(delete(RefusalCount))
    yield inbox
    with get_session() as s:
        s.execute(delete(RefusalCount))


def refuse(times: int, reason="model") -> None:
    for _ in range(times):
        alerts._count_and_alert(reason)


def wait_for_alerts() -> None:
    for thread in threading.enumerate():
        if thread.name == "alert":
            thread.join(10)


def test_the_first_email_comes_after_5_and_then_the_number_doubles(emails):
    refuse(4)
    assert emails == []
    refuse(41)
    assert [e["subject"] for e in emails] == [f"ShopAssist: {n} messages refused" for n in (5, 10, 20, 40)]
    assert emails[0]["to"] == ["owner@example.com"]
    assert "The next email comes at 10." in emails[0]["text"]


@pytest.mark.parametrize(
    "quiet_hours, subjects", [(25, ["ShopAssist: 5 messages refused"]), (23, [])], ids=["a day", "less than a day"]
)
def test_after_a_quiet_day_it_starts_at_5_again(emails, quiet_hours, subjects):
    refuse(12)
    with get_session() as s:
        s.execute(update(RefusalCount).values(last_at=RefusalCount.last_at - timedelta(hours=quiet_hours)))
    emails.clear()
    refuse(5)
    assert [e["subject"] for e in emails] == subjects


def test_the_two_limits_are_counted_apart(emails):
    refuse(4, "model")
    refuse(4, "own")
    assert emails == []
    refuse(1, "own")
    assert len(emails) == 1 and "our own message limit" in emails[0]["text"]


def test_refusals_at_the_same_moment_send_one_email(emails):
    threads = [threading.Thread(target=refuse, args=(1,)) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert len(emails) == 1


def test_a_failed_email_is_sent_at_the_next_refusal_and_the_log_hides_the_address(emails, caplog):
    emails.status = 403
    refuse(5)
    assert "403" in caplog.text and "owner@example.com" not in caplog.text
    emails.status = 200
    emails.clear()
    refuse(1)
    assert [e["subject"] for e in emails] == ["ShopAssist: 6 messages refused"]


def test_nothing_is_counted_or_sent_without_a_key(emails, monkeypatch):
    monkeypatch.setattr(get_settings(), "resend_api_key", None)
    alerts.count_refusal("model")
    wait_for_alerts()
    with get_session() as s:
        assert s.get(RefusalCount, "model") is None


def test_the_api_counts_a_used_up_quota_but_not_other_errors(emails):
    replies = [ModelLimitReached("limit"), RuntimeError("boom"), answer("hello")]
    assistant = ShopAssistant(ScriptedModel(replies=replies), InMemorySaver())
    app.dependency_overrides[get_assistant] = lambda: assistant
    try:
        codes = [
            TestClient(app).post("/chat", json={"message": "hi"}, headers={"X-Customer-Id": "1"}).status_code
            for _ in range(3)
        ]
    finally:
        app.dependency_overrides.clear()
    wait_for_alerts()
    assert codes == [503, 503, 200]
    with get_session() as s:
        assert s.get(RefusalCount, "model").refused == 1


def test_the_api_counts_our_own_limit(emails, monkeypatch):
    def full():
        raise MessageLimitReached("full", retry_after=30)

    monkeypatch.setattr("shopassist.api.count_message", full)
    app.dependency_overrides[get_assistant] = lambda: ShopAssistant(ScriptedModel(replies=[]), InMemorySaver())
    try:
        r = TestClient(app).post("/chat", json={"message": "hi"}, headers={"X-Customer-Id": "1"})
    finally:
        app.dependency_overrides.clear()
    wait_for_alerts()
    assert r.status_code == 429
    with get_session() as s:
        assert s.get(RefusalCount, "own").refused == 1
