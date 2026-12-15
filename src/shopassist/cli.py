"""Interactive chat in the terminal.

Run: uv run python -m shopassist.cli --customer 1
"""

import argparse
import json

from rich.console import Console
from rich.markdown import Markdown

from shopassist.agents import AgentConfigError, AgentError, create_agent
from shopassist.config import get_settings
from shopassist.db import get_session
from shopassist.logging_setup import setup_logging
from shopassist.models import Customer

console = Console()


def show_event(kind: str, data: dict) -> None:
    if kind == "tool_call":
        console.print(f"  [dim]-> {data['name']}({json.dumps(data['input'])})[/dim]")
    elif kind == "tool_result" and data["error"]:
        console.print(f"  [yellow]<- error: {data['output']}[/yellow]")


def main() -> None:
    parser = argparse.ArgumentParser(description="Chat with ShopAssist")
    parser.add_argument("--customer", type=int, default=1, help="signed-in customer id (1-5)")
    args = parser.parse_args()
    setup_logging()  # LOG_LEVEL=WARNING in .env hides the step-by-step lines

    with get_session() as s:
        customer = s.get(Customer, args.customer)
    if customer is None:
        raise SystemExit(f"No customer with id {args.customer}. Did you run the seed script?")

    try:
        agent = create_agent(customer.id)
    except AgentConfigError as e:
        raise SystemExit(str(e)) from None
    provider = get_settings().llm_provider
    console.print(f"[bold]ShopAssist[/bold]: signed in as {customer.name} (using {provider}). Type 'exit' to quit.\n")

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
            result = agent.chat(user, on_event=show_event)
        except AgentConfigError as e:
            raise SystemExit(str(e)) from None
        except AgentError as e:
            console.print(f"[yellow]{e}[/yellow]")
            continue
        except Exception as e:  # e.g. a network failure: keep the chat open
            console.print(f"[red]Request failed: {type(e).__name__}: {e}[/red]")
            continue
        console.print(Markdown(result.text))
        u = result.usage
        console.print(f"[dim]({u.api_calls} API calls, {u.input_tokens} in / {u.output_tokens} out tokens)[/dim]\n")


if __name__ == "__main__":
    main()
