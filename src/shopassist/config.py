from functools import lru_cache
from typing import Literal

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """App settings, read from environment variables or a local .env file."""

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    database_url: str = "postgresql+psycopg://shopassist:shopassist@127.0.0.1:5444/shopassist"
    sql_echo: bool = False  # print every SQL query to the console (handy while learning/debugging)
    # How much ShopAssist logs. INFO: each step (model calls, tools, search). DEBUG: also message text and tool output.
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"
    # Where the Streamlit page (ui.py) finds the API.
    api_url: str = "http://127.0.0.1:8000"
    # How long the page waits while nothing arrives. VS Code's launch.json raises it, so you can pause at a breakpoint.
    page_timeout_seconds: float = 120

    # The most chat messages the API accepts, from everyone together. One message makes several model calls,
    # and Gemini's free tier allows 15 calls a minute. 0 = no limit.
    message_limit_per_minute: int = Field(default=4, ge=0)
    message_limit_per_day: int = Field(default=200, ge=0)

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


@lru_cache
def get_settings() -> Settings:
    return Settings()
