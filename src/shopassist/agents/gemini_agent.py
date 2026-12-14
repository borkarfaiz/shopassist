"""Gemini: translates between our agent loop (base.py) and the Google Gemini API.

Compare with anthropic_agent.py. Same three methods, different names on the wire:

                      Claude                   Gemini
    model's turn      role "assistant"         role "model"
    tool request      tool_use block           function_call part
    tool answer       tool_result block        function_response part
"""

import json

from google import genai
from google.genai import errors, types

from shopassist.agents.base import (
    SYSTEM_PROMPT,
    AgentError,
    BaseAgent,
    ModelTurn,
    ToolCall,
    ToolResult,
    require_key,
)
from shopassist.tools import TOOLS

# Our tool schemas are plain JSON Schema, so we only need to rename the fields.
GEMINI_TOOLS = [
    types.Tool(
        function_declarations=[
            types.FunctionDeclaration(
                name=t["name"],
                description=t["description"],
                parameters_json_schema=t["input_schema"],
            )
            for t in TOOLS
        ]
    )
]


class GeminiAgent(BaseAgent):
    def __init__(self, customer_id: int, client: genai.Client | None = None):
        super().__init__(customer_id)
        self.client = client or genai.Client(api_key=require_key(self.settings.gemini_api_key, "GEMINI_API_KEY"))

    def _add_user_message(self, text: str) -> None:
        self.history.append(types.Content(role="user", parts=[types.Part(text=text)]))

    def _call_model(self) -> ModelTurn:
        response = self._send()
        candidate = response.candidates[0] if response.candidates else None
        if not candidate or not candidate.content or not candidate.content.parts:
            raise AgentError("The model returned an empty answer. Please rephrase.")

        # Append the model's turn unchanged: it carries "thought signatures"
        # that Gemini requires back on the next request.
        self.history.append(candidate.content)

        parts = candidate.content.parts
        text = "".join(p.text for p in parts if p.text and not p.thought).strip()
        if candidate.finish_reason == types.FinishReason.MAX_TOKENS:
            text += "\n\n[response truncated]"
        calls = [
            ToolCall(p.function_call.id, p.function_call.name, p.function_call.args or {})
            for p in parts
            if p.function_call
        ]

        turn = ModelTurn(text, calls)
        if meta := response.usage_metadata:
            turn.input_tokens = meta.prompt_token_count or 0
            turn.output_tokens = (meta.candidates_token_count or 0) + (meta.thoughts_token_count or 0)
        return turn

    def _add_tool_results(self, results: list[ToolResult]) -> None:
        parts = [
            types.Part(
                function_response=types.FunctionResponse(id=r.call.id, name=r.call.name, response=json.loads(r.output))
            )
            for r in results
        ]
        self.history.append(types.Content(role="user", parts=parts))

    def _send(self) -> types.GenerateContentResponse:
        level = self.settings.gemini_thinking_level
        try:
            return self.client.models.generate_content(
                model=self.settings.gemini_model,
                contents=self.history,
                config=types.GenerateContentConfig(
                    system_instruction=SYSTEM_PROMPT,
                    tools=GEMINI_TOOLS,
                    thinking_config=types.ThinkingConfig(thinking_level=level.upper()) if level else None,
                    # We run tools ourselves, so the SDK must not do it for us.
                    automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
                ),
            )
        except errors.APIError as e:
            if e.code == 429:
                raise AgentError("Gemini free-tier limit reached. Wait a minute and try again.") from e
            raise AgentError(f"Gemini error {e.code}: {e.message}") from e
