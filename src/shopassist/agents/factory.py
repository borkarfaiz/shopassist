"""Pick the agent from LLM_PROVIDER.

Plain if/else on purpose, so "Go to Definition" works. With 4-5 providers, switch to a registry dict.
"""

from shopassist.agents.anthropic_agent import AnthropicAgent
from shopassist.agents.base import BaseAgent
from shopassist.agents.gemini_agent import GeminiAgent
from shopassist.config import get_settings


def create_agent(customer_id: int) -> BaseAgent:
    if get_settings().llm_provider == "anthropic":
        return AnthropicAgent(customer_id)
    return GeminiAgent(customer_id)
