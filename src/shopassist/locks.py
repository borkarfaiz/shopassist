"""One message at a time per conversation, shared by every process that uses the same database.

A threading.Lock only works inside one process. In production there are several API processes, and the
CLI is one more, so the lock has to live in something they all share. We already have Postgres, so we use
its "advisory locks": a lock on a number we choose, not on a table or row.

If a process crashes, its connection closes and Postgres releases the lock by itself.
"""

from collections.abc import Iterator
from contextlib import contextmanager

from sqlalchemy import NullPool, create_engine, func, select

from shopassist.config import get_settings

# The lock belongs to a database connection, so each message being answered keeps one open. These are
# separate from db.py's pool: otherwise many chats at once could use it up, and their tools would get none.
# AUTOCOMMIT: don't sit in an open transaction while the model is thinking.
_engine = create_engine(get_settings().database_url, poolclass=NullPool, isolation_level="AUTOCOMMIT")


@contextmanager
def conversation_lock(conversation_id: str) -> Iterator[bool]:
    """Try to lock a conversation, without waiting. Yields False if someone else is already answering it."""
    key = func.hashtextextended(conversation_id, 0)  # advisory locks need a number, so hash the id
    with _engine.connect() as connection:  # closing the connection releases the lock
        yield connection.scalar(select(func.pg_try_advisory_lock(key)))
