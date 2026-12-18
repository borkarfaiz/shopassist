"""One place that decides where log lines go and how they look.

Modules only *write* logs (`log = logging.getLogger(__name__)`, then `log.info(...)`).
Each entry point (CLI, API, scripts) calls setup_logging() once to make them *visible*.
Without it, Python drops everything below WARNING, which is why INFO lines never showed up.
"""

import logging

from shopassist.config import get_settings


def setup_logging() -> None:
    settings = get_settings()
    # Libraries (httpx, google-genai, ...) only show warnings and errors, to keep the output readable.
    logging.basicConfig(
        level=logging.WARNING,
        format="%(asctime)s %(levelname)-7s %(name)s:%(lineno)d: %(message)s",
        datefmt="%H:%M:%S",
    )
    # Our own code ("shopassist.*") logs at the level you choose with LOG_LEVEL.
    logging.getLogger("shopassist").setLevel(settings.log_level)
    # SQL_ECHO: show every SQL query, through the same printer and format as our own logs.
    if settings.sql_echo:
        logging.getLogger("sqlalchemy.engine").setLevel(logging.INFO)
