"""create_agent() picks the class from LLM_PROVIDER and explains a missing key."""

import pytest

from shopassist.agents import AgentConfigError, create_agent, factory
from shopassist.agents import base as base_module
from shopassist.agents.anthropic_agent import AnthropicAgent
from shopassist.agents.gemini_agent import GeminiAgent
from shopassist.config import Settings


def use_settings(monkeypatch, **values):
    defaults = {"gemini_api_key": None, "anthropic_api_key": None}
    settings = Settings(_env_file=None, **(defaults | values))
    monkeypatch.setattr(factory, "get_settings", lambda: settings)
    monkeypatch.setattr(base_module, "get_settings", lambda: settings)


@pytest.mark.parametrize(("provider", "expected"), [("gemini", GeminiAgent), ("anthropic", AnthropicAgent)])
def test_provider_setting_picks_the_agent(monkeypatch, provider, expected):
    use_settings(monkeypatch, llm_provider=provider, **{f"{provider}_api_key": "test-key"})
    assert type(create_agent(1)) is expected


@pytest.mark.parametrize("provider", ["gemini", "anthropic"])
def test_missing_key_is_a_clear_error(monkeypatch, provider):
    use_settings(monkeypatch, llm_provider=provider)
    with pytest.raises(AgentConfigError, match=f"{provider.upper()}_API_KEY"):
        create_agent(1)
