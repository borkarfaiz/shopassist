"""Claude: translates between our agent loop (base.py) and the Anthropic Messages API."""

import anthropic

from shopassist.agents.base import (
    SYSTEM_PROMPT,
    AgentConfigError,
    AgentError,
    BaseAgent,
    ModelTurn,
    ToolCall,
    ToolResult,
    require_key,
)
from shopassist.tools import TOOLS


class AnthropicAgent(BaseAgent):
    def __init__(self, customer_id: int, client: anthropic.Anthropic | None = None):
        super().__init__(customer_id)
        self.client = client or anthropic.Anthropic(
            api_key=require_key(self.settings.anthropic_api_key, "ANTHROPIC_API_KEY")
        )

    def _add_user_message(self, text: str) -> None:
        self.history.append({"role": "user", "content": text})

    def _call_model(self) -> ModelTurn:
        response = self._send()
        if response.stop_reason == "refusal":
            raise AgentError("The model declined to answer that. Please rephrase.")

        # Append the FULL content (text + tool_use + thinking blocks), not just the text.
        # The next request has to see exactly what the model produced.
        self.history.append({"role": "assistant", "content": response.content})

        text = "".join(b.text for b in response.content if b.type == "text").strip()
        calls: list[ToolCall] = []
        if response.stop_reason == "tool_use":
            calls = [ToolCall(b.id, b.name, b.input) for b in response.content if b.type == "tool_use"]
        elif response.stop_reason == "max_tokens":
            text += "\n\n[response truncated]"
        return ModelTurn(text, calls, response.usage.input_tokens, response.usage.output_tokens)

    def _add_tool_results(self, results: list[ToolResult]) -> None:
        self.history.append(
            {
                "role": "user",
                "content": [
                    {
                        "type": "tool_result",
                        "tool_use_id": r.call.id,  # must match the tool_use block
                        "content": r.output,
                        "is_error": r.is_error,
                    }
                    for r in results
                ],
            }
        )

    def _send(self):
        try:
            return self.client.beta.messages.create(
                model=self.settings.anthropic_model,
                max_tokens=16000,
                system=SYSTEM_PROMPT,
                tools=TOOLS,
                messages=self.history,
                output_config={"effort": self.settings.anthropic_effort},
                # If a safety classifier declines, the API retries on a fallback model
                # automatically instead of returning a refusal.
                betas=["server-side-fallback-2026-07-01"],
                fallbacks="default",
            )
        except anthropic.AuthenticationError as e:
            raise AgentConfigError("ANTHROPIC_API_KEY is invalid. Check your .env file.") from e
        except anthropic.RateLimitError as e:
            raise AgentError("Claude rate limit reached. Wait a minute and try again.") from e
        except anthropic.APIStatusError as e:
            raise AgentError(f"Claude error {e.status_code}: {e.message}") from e
        except anthropic.APIConnectionError as e:
            raise AgentError("Network error talking to Claude. Try again.") from e
