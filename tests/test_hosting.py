"""What a hosted database needs: its own address format, a direct connection, and surviving its sleep."""

import subprocess
import sys

import pytest
from pydantic import ValidationError
from sqlalchemy import text

from shopassist.config import Settings
from shopassist.db import engine
from shopassist.graph import postgres_checkpointer


@pytest.mark.parametrize("scheme", ["postgres", "postgresql", "postgresql+psycopg"])
def test_a_hosts_database_address_works_as_it_is(scheme):
    url = Settings(database_url=f"{scheme}://me:pw@ep-x.neon.tech/shop?sslmode=require").database_url
    assert url == "postgresql+psycopg://me:pw@ep-x.neon.tech/shop?sslmode=require"


def test_a_pooled_address_is_refused_without_showing_the_password():
    with pytest.raises(ValidationError, match="direct address") as e:
        Settings(database_url="postgresql://me:hunter2@ep-x-pooler.neon.tech/shop")
    assert "hunter2" not in str(e.value)


def test_the_checkpointer_survives_a_database_that_closed_its_connections():
    checkpointer = postgres_checkpointer()
    try:
        config = {"configurable": {"thread_id": "nobody"}}
        assert checkpointer.get_tuple(config) is None
        with engine.connect() as conn:  # what going to sleep does to them
            conn.execute(
                text(
                    "SELECT pg_terminate_backend(pid) FROM pg_stat_activity "
                    "WHERE datname = current_database() AND pid <> pg_backend_pid()"
                )
            )
        assert checkpointer.get_tuple(config) is None
    finally:
        checkpointer.conn.close()


def test_starting_the_api_loads_no_model_library():
    """Loading one costs seconds on a small host, so only the chosen provider's is loaded, on the first message."""
    code = (
        "import sys, shopassist.api; print([m for m in ('anthropic', 'langchain_google_genai') if m in sys.modules])"
    )
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert result.stdout.strip() == "[]"
