"""Shared test setup. pytest imports this first, so every test uses the test database, never the development one."""

import os
import subprocess
import sys
from pathlib import Path

import pytest
from sqlalchemy import create_engine, make_url, text
from sqlalchemy.exc import OperationalError

from shopassist.config import get_settings


def use_test_database() -> None:
    """Switch DATABASE_URL to `<name>_test`. Has to run before shopassist.db is imported: that creates the engine."""
    url = make_url(get_settings().database_url)
    if not url.database.endswith("_test"):
        url = url.set(database=f"{url.database}_test")
    os.environ["DATABASE_URL"] = url.render_as_string(hide_password=False)
    # No message limit unless a test sets one: the API tests send many messages within a minute.
    os.environ["MESSAGE_LIMIT_PER_MINUTE"] = os.environ["MESSAGE_LIMIT_PER_DAY"] = "0"
    # Never send a real email, even if .env has a key.
    os.environ["RESEND_API_KEY"] = os.environ["ALERT_EMAIL"] = ""
    get_settings.cache_clear()


use_test_database()

from shopassist import embeddings  # noqa: E402
from shopassist.db import engine  # noqa: E402
from shopassist.seed import seed  # noqa: E402


@pytest.fixture(scope="session", autouse=True)
def migrated_test_database():
    """Create the test database if it's missing, bring its tables up to date and load the demo data."""
    name = engine.url.database
    if not name.endswith("_test"):  # the tests delete data, so never run them on a real database
        pytest.exit(f"Refusing to run: the tests would use the database '{name}'.", returncode=1)

    # CREATE DATABASE can't run inside a transaction, and needs a connection to another database.
    server = create_engine(engine.url.set(database="postgres"), isolation_level="AUTOCOMMIT")
    try:
        with server.connect() as conn:
            if not conn.scalar(text("SELECT 1 FROM pg_database WHERE datname = :name"), {"name": name}):
                conn.execute(text(f'CREATE DATABASE "{name}"'))
    except OperationalError as error:
        pytest.exit(f"The tests need Postgres. Start it with: docker compose up -d db\n{error.orig}", returncode=1)
    finally:
        server.dispose()

    # In its own process, because alembic's logging setup would switch off the app's loggers here.
    root = Path(__file__).parent.parent
    subprocess.run([sys.executable, "-m", "alembic", "upgrade", "head"], cwd=root, check=True)
    seed()


@pytest.fixture(autouse=True)
def no_real_embedding_calls(monkeypatch):
    """Tests never call the embedding API: it's slow, needs a key, and uses free-tier quota.

    Search falls back to keyword matching unless a test installs a fake (see test_search.py).
    """

    def offline(texts, task_type):
        raise embeddings.EmbeddingError("Embedding API calls are disabled in tests")

    monkeypatch.setattr(embeddings, "_embed", offline)


@pytest.fixture
def clean_db():
    """The seeded data, for tests that add orders or refunds."""
    seed()  # also empties refunds, through the foreign key to orders
    yield
    seed()
