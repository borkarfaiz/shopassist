import re
from functools import lru_cache
from typing import Literal

from pydantic import Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """App settings, read from environment variables or a local .env file."""

    # hide_input_in_errors: a rejected DATABASE_URL would otherwise print its password in the log.
    model_config = SettingsConfigDict(env_file=".env", extra="ignore", hide_input_in_errors=True)

    database_url: str = "postgresql+psycopg://shopassist:shopassist@127.0.0.1:5444/shopassist"
    sql_echo: bool = False  # print every SQL query to the console (handy while learning/debugging)
    # How much ShopAssist logs. INFO: each step (model calls, tools, search). DEBUG: also message text and tool output.
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"
    # Where the Streamlit page (ui.py) finds the API.
    api_url: str = "http://127.0.0.1:8000"
    # How long the page waits while nothing arrives, and how long for a sleeping API to wake up.
    # VS Code's launch.json raises it, so you can pause at a breakpoint.
    page_timeout_seconds: float = 120

    # The most chat messages the API accepts, from everyone together. One message makes several model calls,
    # and Gemini's free tier allows 15 calls a minute. 0 = no limit. Set both before using a paid key:
    # they are what caps the bill.
    message_limit_per_minute: int = Field(default=0, ge=0)
    message_limit_per_day: int = Field(default=0, ge=0)

    # An email to the owner when visitors are refused because of a limit (alerts.py). Both unset = no emails.
    resend_api_key: SecretStr | None = None
    alert_email: str | None = None

    # Needed to approve or reject refunds (header X-Staff-Key). Unset = nobody can.
    staff_key: SecretStr | None = None

    # Which LLM runs the agent. Switching provider only needs this line plus that provider's key.
    llm_provider: Literal["gemini", "anthropic"] = "gemini"

    # The longest one model call may take before we give up on it (Gemini accepts 10 or more).
    model_timeout_seconds: float = 30

    # SecretStr keeps keys out of logs and error messages.
    gemini_api_key: SecretStr | None = None
    gemini_model: str = "gemini-3.8-flash"
    # How hard the model thinks before answering. Higher is slower. Unset = the model's default.
    gemini_thinking_level: Literal["minimal", "low", "medium", "high"] | None = None
    # Turns text into vectors for search by meaning. Uses GEMINI_API_KEY, whichever LLM_PROVIDER you pick.
    gemini_embedding_model: str = "gemini-embedding-001"

    anthropic_api_key: SecretStr | None = None
    anthropic_model: str = "claude-opus-5-5"
    anthropic_effort: str = "medium"  # low | medium | high | xhigh | max

    @field_validator("database_url")
    @classmethod
    def _accept_a_hosts_address(cls, url: str) -> str:
        """Take the address as Neon and others show it, without the name of our driver (psycopg 3)."""
        if "-pooler." in url:
            # A pooler hands each query to any connection, but locks.py needs its lock to stay on one.
            raise ValueError('use the direct address, not the pooled one (on Neon: turn off "Connection pooling")')
        return re.sub(r"^postgres(ql)?://", "postgresql+psycopg://", url)


@lru_cache
def get_settings() -> Settings:
    return Settings()
