"""The same agent loop as agent.py, using Google Gemini (which has a free tier).

Compare the two files side by side. The loop is identical; only the names differ:

                      Claude (agent.py)             Gemini (this file)
    history           messages                      contents
    model's turn      role "assistant"              role "model"
    tool request      tool_use block                function_call part
    tool answer       tool_result block             function_response part

The tools, validation and security checks are shared (tools.py).
"""

import json
from typing import Any

from google import genai
from google.genai import types

from shopassist.agent import MAX_TURNS, SYSTEM_PROMPT, AgentResult, OnEvent, Usage
from shopassist.config import get_settings
from shopassist.tools import TOOLS, execute_tool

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


class GeminiAgent:
    def __init__(self, customer_id: int, client: genai.Client | None = None):
        self.customer_id = customer_id
        self.settings = get_settings()
        key = self.settings.gemini_api_key
        self.client = client or genai.Client(api_key=(key and key.get_secret_value()) or None)
        self.contents: list[types.Content] = []  # conversation memory for this session

    def _call_model(self):
        level = self.settings.gemini_thinking_level
        thinking = types.ThinkingConfig(thinking_level=level.upper()) if level else None
        return self.client.models.generate_content(
            model=self.settings.gemini_model,
            contents=self.contents,
            config=types.GenerateContentConfig(
                system_instruction=SYSTEM_PROMPT,
                tools=GEMINI_TOOLS,
                thinking_config=thinking,
                # We run tools ourselves, so the SDK must not do it for us.
                automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
            ),
        )

    def chat(self, user_text: str, on_event: OnEvent | None = None) -> AgentResult:
        start = len(self.contents)
        try:
            return self._run(user_text, on_event or (lambda *_: None))
        except Exception:
            # e.g. a free-tier rate limit: drop the unfinished turn so the user can simply retry
            del self.contents[start:]
            raise

    def _run(self, user_text: str, emit: OnEvent) -> AgentResult:
        usage = Usage()
        tool_calls: list[dict[str, Any]] = []
        self.contents.append(types.Content(role="user", parts=[types.Part(text=user_text)]))

        for _ in range(MAX_TURNS):
            response = self._call_model()
            usage.api_calls += 1
            if meta := response.usage_metadata:
                usage.input_tokens += meta.prompt_token_count or 0
                usage.output_tokens += (meta.candidates_token_count or 0) + (meta.thoughts_token_count or 0)

            candidate = response.candidates[0] if response.candidates else None
            if not candidate or not candidate.content or not candidate.content.parts:
                del self.contents[-1:]  # nothing usable came back
                return AgentResult("Sorry, I couldn't answer that. Please rephrase.", usage, tool_calls)

            # Append the model's turn unchanged: it carries "thought signatures"
            # that Gemini requires back on the next request.
            self.contents.append(candidate.content)
            calls = [p.function_call for p in candidate.content.parts if p.function_call]

            if not calls:
                text = "".join(p.text for p in candidate.content.parts if p.text and not p.thought).strip()
                if candidate.finish_reason == types.FinishReason.MAX_TOKENS:
                    text += "\n\n[response truncated]"
                return AgentResult(text, usage, tool_calls)

            results = []
            for call in calls:
                args = call.args or {}
                emit("tool_call", {"name": call.name, "input": args})
                output, is_error = execute_tool(call.name, args, self.customer_id)
                emit("tool_result", {"name": call.name, "output": output, "error": is_error})
                tool_calls.append({"name": call.name, "input": args, "is_error": is_error})
                results.append(
                    types.Part(
                        function_response=types.FunctionResponse(
                            id=call.id, name=call.name, response=json.loads(output)
                        )
                    )
                )
            # All results go back in one message, same as with Claude.
            self.contents.append(types.Content(role="user", parts=results))

        return AgentResult(
            "Sorry, I couldn't finish that request. Let me hand you to a human agent.",
            usage,
            tool_calls,
        )
