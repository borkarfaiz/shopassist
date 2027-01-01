"""Emails the owner when visitors are refused because a limit is reached: the sign that the demo needs more room.

Not one email per refusal. The first comes after 5, and then the number doubles: 10, 20, 40... So 1,000 refusals
are 8 emails. After a day without refusals it starts at 5 again, so the next wave of visitors isn't missed.

Counted in Postgres, not in memory: the free host restarts the API often, which would reset the count.
Sent through Resend's web API, because Render blocks normal email (SMTP) on free services.

Send yourself a test email: uv run python -m shopassist.alerts
"""

import logging
import threading
from datetime import datetime, timedelta
from typing import Literal

import httpx
from sqlalchemy import func, select, update
from sqlalchemy.dialects.postgresql import insert

from shopassist.config import get_settings
from shopassist.db import get_session
from shopassist.models import RefusalCount

log = logging.getLogger(__name__)

FIRST_ALERT = 5
QUIET = timedelta(days=1)
RESEND_URL = "https://api.resend.com/emails"
SENDER = "ShopAssist <onboarding@resend.dev>"  # Resend's test address: it only delivers to the account's own email

Reason = Literal["model", "own"]
ADVICE: dict[Reason, tuple[str, str]] = {
    "model": (
        "the model provider's limit",
        "To allow more: turn on billing for the model's key. Set MESSAGE_LIMIT_PER_MINUTE and MESSAGE_LIMIT_PER_DAY "
        "first, because they cap the bill.",
    ),
    "own": (
        "our own message limit",
        "To allow more: raise MESSAGE_LIMIT_PER_MINUTE or MESSAGE_LIMIT_PER_DAY, if the model's quota has room.",
    ),
}


class AlertError(Exception):
    """The email wasn't sent."""


def count_refusal(reason: Reason) -> None:
    """Count one refused message, and send an email if it's time. In its own thread, so the visitor doesn't wait."""
    settings = get_settings()
    if settings.resend_api_key and settings.alert_email:  # not set (your computer, the tests): no alerts
        threading.Thread(target=_count_and_alert, args=(reason,), name="alert").start()


def _count_and_alert(reason: Reason) -> None:
    try:
        due = _count(reason)
        if due is None:
            return
        refused, since = due
        limit, advice = ADVICE[reason]
        try:
            send_email(
                f"ShopAssist: {refused} messages refused",
                f"{refused} messages were refused since {since:%d %B %Y}, because {limit} was reached.\n\n"
                f"{advice}\n\nThe next email comes at {refused * 2}.",
            )
        except AlertError:
            _try_again_next_time(reason, refused)
            raise
        log.info("Sent an alert: %d messages refused (%s)", refused, reason)
    except Exception as e:  # an alert must never break anything else
        log.error("Couldn't count or send an alert: %s: %s", type(e).__name__, e)


def _count(reason: Reason) -> tuple[int, datetime] | None:
    """Add one. Returns how many since when if an email is due, and moves the next email to twice that number."""
    with get_session() as s:
        now = s.scalar(select(func.localtimestamp()))
        new_row = insert(RefusalCount).values(reason=reason, refused=0, alert_at=FIRST_ALERT, since=now, last_at=now)
        s.execute(new_row.on_conflict_do_nothing())
        # Locked until commit, so two refusals at once can't both send the same email.
        row = s.get_one(RefusalCount, reason, with_for_update=True)
        if row.last_at < now - QUIET:
            row.refused, row.alert_at, row.since = 0, FIRST_ALERT, now
        row.refused += 1
        row.last_at = now
        if row.refused < row.alert_at:
            return None
        row.alert_at = row.refused * 2
        return row.refused, row.since


def _try_again_next_time(reason: Reason, refused: int) -> None:
    """The email failed, so the next refusal sends it instead of waiting for twice the number."""
    with get_session() as s:
        this_alert = (RefusalCount.reason == reason) & (RefusalCount.alert_at == refused * 2)
        s.execute(update(RefusalCount).where(this_alert).values(alert_at=refused))


def send_email(subject: str, text: str) -> None:
    settings = get_settings()
    try:
        r = httpx.post(
            RESEND_URL,
            headers={"Authorization": f"Bearer {settings.resend_api_key.get_secret_value()}"},
            json={"from": SENDER, "to": [settings.alert_email], "subject": subject, "text": text},
            timeout=10,
        )
    except httpx.HTTPError as e:
        raise AlertError(f"can't reach Resend ({type(e).__name__})") from None
    if r.is_error:
        # Only the status: Resend's message can contain the email address.
        raise AlertError(f"Resend answered {r.status_code}. 401: wrong key. 403: not the email of the Resend account")


if __name__ == "__main__":
    if not (get_settings().resend_api_key and get_settings().alert_email):
        raise SystemExit("Put RESEND_API_KEY and ALERT_EMAIL in .env first.")
    try:
        send_email("ShopAssist: test", "Alerts work. This is only a test.")
    except AlertError as e:
        raise SystemExit(f"Not sent: {e}") from None
    print("Sent. Check your inbox, and the spam folder.")
