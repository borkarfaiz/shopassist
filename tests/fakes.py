"""A fake chat model for tests: it replies from a script instead of calling Gemini or Claude."""

import re
from collections.abc import Iterator
from typing import Any

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, AIMessageChunk, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatGenerationChunk, ChatResult

from shopassist.specialists import SUPERVISOR_PROMPT


def answer(text: str, input_tokens: int = 10, output_tokens: int = 5) -> AIMessage:
    """A final answer."""
    usage = {
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "total_tokens": input_tokens + output_tokens,
    }
    return AIMessage(content=text, usage_metadata=usage)


def tool_call(name: str, args: dict, call_id: str = "call-1", text: str = "") -> AIMessage:
    """The model asking for one tool. Some models also write a line first, e.g. "Let me look that up."."""
    usage = {"input_tokens": 10, "output_tokens": 5, "total_tokens": 15}
    return AIMessage(content=text, tool_calls=[{"name": name, "args": args, "id": call_id}], usage_metadata=usage)


class ScriptedModel(BaseChatModel):
    """Returns `replies` in order (an Exception in the list is raised instead), and records what it was sent.

    The supervisor's calls have their own script, `routes`, so `replies` and `seen` hold only the
    specialists' calls. The last route repeats, so most tests don't have to mention routing.
    """

    replies: list[Any]
    seen: list[list[BaseMessage]] = []
    routes: list[Any] = ["order"]
    routing_seen: list[list[BaseMessage]] = []
    tools_offered: list[list[str]] = []  # tool names given to the specialist, one entry per call in `seen`
    repeat_last: bool = False  # keep returning the last reply forever (to test the MAX_TURNS cap)

    @property
    def _llm_type(self) -> str:
        return "scripted"

    def bind_tools(self, tools, **kwargs):
        return self.bind(tools=tools)

    def _generate(self, messages, stop=None, run_manager=None, **kwargs) -> ChatResult:
        if messages[0].content == SUPERVISOR_PROMPT:
            self.routing_seen.append(list(messages))
            route = self.routes[0] if len(self.routes) == 1 else self.routes.pop(0)
            reply = answer(route, input_tokens=3, output_tokens=1) if isinstance(route, str) else route
        else:
            self.seen.append(list(messages))
            self.tools_offered.append([t["name"] for t in kwargs.get("tools", [])])
            reply = self.replies[0] if self.repeat_last and len(self.replies) == 1 else self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        # A fresh copy each time: LangGraph replaces a saved message that has the same id.
        return ChatResult(generations=[ChatGeneration(message=reply.model_copy(update={"id": None}))])

    def _stream(self, messages, stop=None, run_manager=None, **kwargs) -> Iterator[ChatGenerationChunk]:
        """The same reply word by word. LangChain calls this instead of _generate when someone wants the tokens."""
        reply = self._generate(messages, stop, run_manager, **kwargs).generations[0].message
        for word in re.findall(r"\S+\s*", reply.text):
            yield ChatGenerationChunk(message=AIMessageChunk(content=word))
        yield ChatGenerationChunk(
            message=AIMessageChunk(content="", tool_calls=reply.tool_calls, usage_metadata=reply.usage_metadata)
        )
