"""Pick the agent from LLM_PROVIDER. To add a provider: write a BaseAgent subclass, add it here."""

from shopassist.agents.anthropic_agent import AnthropicAgent
from shopassist.agents.base import BaseAgent
from shopassist.agents.gemini_agent import GeminiAgent
from shopassist.config import get_settings

AGENTS: dict[str, type[BaseAgent]] = {
    "anthropic": AnthropicAgent,
    "gemini": GeminiAgent,
}


def create_agent(customer_id: int) -> BaseAgent:
    return AGENTS[get_settings().llm_provider](customer_id)
