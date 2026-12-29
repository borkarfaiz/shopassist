"""A cap on chat messages, so a public demo can't use up the model's quota (or a paid key's money).

The cap is for everyone together. A cap per visitor would need to know who the visitor is: there is no login,
and the API only sees the chat page's address. So one visitor can use it up for the others.

Counted in Postgres, not in memory: a restart doesn't reset it, and several API processes share it.
"""

import math
from datetime import timedelta

from sqlalchemy import delete, func, select

from shopassist.config import get_settings
from shopassist.db import get_session
from shopassist.models import MessageLog

LOCK_KEY = 727_001  # any number that no other advisory lock uses (locks.py hashes conversation ids)


class MessageLimitReached(Exception):
    """The message is safe to show to the visitor."""

    def __init__(self, message: str, retry_after: int):
        super().__init__(message)
        self.retry_after = retry_after  # seconds


def count_message() -> None:
    """Count one message, or raise MessageLimitReached. A refused message isn't counted."""
    settings = get_settings()
    limits = [
        (settings.message_limit_per_day, timedelta(days=1), "day"),  # first: it means the longer wait
        (settings.message_limit_per_minute, timedelta(minutes=1), "minute"),
    ]
    if not any(limit for limit, _, _ in limits):
        return
    with get_session() as s:
        # One at a time until commit, so two messages can't both take the last place.
        s.execute(select(func.pg_advisory_xact_lock(LOCK_KEY)))
        now = s.scalar(select(func.localtimestamp()))  # the database's clock, the same one that fills created_at
        s.execute(delete(MessageLog).where(MessageLog.created_at <= now - timedelta(days=1)))
        for limit, window, name in limits:
            if not limit:
                continue
            newest_first = select(MessageLog.created_at).where(MessageLog.created_at > now - window)
            # The limit-th newest message: if the window has one, it is full until that one leaves it.
            oldest = s.scalar(newest_first.order_by(MessageLog.created_at.desc()).offset(limit - 1).limit(1))
            if oldest is not None:
                seconds = math.ceil((oldest + window - now).total_seconds())
                wait = f"in {seconds} seconds" if name == "minute" else "later"
                raise MessageLimitReached(
                    f"This demo takes at most {limit} messages a {name}. Try again {wait}.", retry_after=seconds
                )
        s.add(MessageLog())
