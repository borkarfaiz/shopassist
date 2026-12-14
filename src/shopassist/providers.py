"""Pick the LLM provider from settings. The rest of the app only calls create_agent()."""

from shopassist.agent import ShopAssistAgent
from shopassist.config import get_settings
from shopassist.gemini_agent import GeminiAgent


def create_agent(customer_id: int) -> ShopAssistAgent | GeminiAgent:
    settings = get_settings()
    if settings.llm_provider == "anthropic":
        return ShopAssistAgent(customer_id)
    if not (settings.gemini_api_key and settings.gemini_api_key.get_secret_value()):
        raise SystemExit("GEMINI_API_KEY is missing. Create a free key at aistudio.google.com and add it to .env.")
    return GeminiAgent(customer_id)
