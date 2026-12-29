"""Pick the agent from LLM_PROVIDER.

Plain if/else on purpose, so "Go to Definition" works. With 4-5 providers, switch to a registry dict.
Imported only when chosen: a provider's library is slow to load, which counts on a small host.
"""

from shopassist.agents.base import BaseAgent
from shopassist.config import get_settings


def create_agent(customer_id: int) -> BaseAgent:
    if get_settings().llm_provider == "anthropic":
        from shopassist.agents.anthropic_agent import AnthropicAgent

        return AnthropicAgent(customer_id)
    from shopassist.agents.gemini_agent import GeminiAgent

    return GeminiAgent(customer_id)
