"""Interactive chat in the terminal, using the LangGraph agent (graph.py).

Run: uv run python -m shopassist.cli --customer 1
     uv run python -m shopassist.cli --customer 1 --conversation <id>   # continue a saved conversation
"""

import argparse
import json
import uuid

from rich.console import Console
from rich.markdown import Markdown

from shopassist.agents import AgentConfigError, AgentError
from shopassist.config import get_settings
from shopassist.db import get_session
from shopassist.graph import ShopAssistant, build_chat_model, postgres_checkpointer
from shopassist.logging_setup import setup_logging
from shopassist.models import Customer

console = Console()


def main() -> None:
    parser = argparse.ArgumentParser(description="Chat with ShopAssist")
    parser.add_argument("--customer", type=int, default=1, help="signed-in customer id (1-5)")
    parser.add_argument("--conversation", help="id of a saved conversation to continue")
    args = parser.parse_args()
    setup_logging()  # LOG_LEVEL=WARNING in .env hides the step-by-step lines

    with get_session() as s:
        customer = s.get(Customer, args.customer)
    if customer is None:
        raise SystemExit(f"No customer with id {args.customer}. Did you run the seed script?")

    try:
        assistant = ShopAssistant(build_chat_model(), postgres_checkpointer())
    except AgentConfigError as e:
        raise SystemExit(str(e)) from None
    conversation_id = args.conversation or uuid.uuid4().hex
    if args.conversation and assistant.owner(conversation_id) != customer.id:
        raise SystemExit("No such conversation for this customer.")

    provider = get_settings().llm_provider
    console.print(f"[bold]ShopAssist[/bold]: signed in as {customer.name} (using {provider}). Type 'exit' to quit.")
    console.print(f"[dim]Conversation {conversation_id} (saved; continue it later with --conversation)[/dim]\n")

    while True:
        try:
            user = console.input("[bold cyan]you> [/bold cyan]").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if user.lower() in {"exit", "quit"}:
            break
        if not user:
            continue
        try:
            result = assistant.chat(conversation_id, customer.id, user)
        except AgentConfigError as e:
            raise SystemExit(str(e)) from None
        except AgentError as e:
            console.print(f"[yellow]{e}[/yellow]")
            continue
        except Exception as e:  # e.g. a network failure: keep the chat open
            console.print(f"[red]Request failed: {type(e).__name__}: {e}[/red]")
            continue
        console.print(f"  [dim]{result.agent} agent[/dim]")
        for call in result.tool_calls:
            console.print(f"  [dim]-> {call.name}({json.dumps(call.input)})[/dim]")
        console.print(Markdown(result.text))
        u = result.usage
        console.print(f"[dim]({u.api_calls} API calls, {u.input_tokens} in / {u.output_tokens} out tokens)[/dim]\n")


if __name__ == "__main__":
    main()
