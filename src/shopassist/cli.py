"""Interactive chat in the terminal.

Run: uv run python -m shopassist.cli --customer 1
"""

import argparse
import json

import anthropic
from google.genai import errors as gemini_errors
from rich.console import Console
from rich.markdown import Markdown

from shopassist.config import get_settings
from shopassist.db import get_session
from shopassist.models import Customer
from shopassist.providers import create_agent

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

    with get_session() as s:
        customer = s.get(Customer, args.customer)
    if customer is None:
        raise SystemExit(f"No customer with id {args.customer}. Did you run the seed script?")

    agent = create_agent(customer.id)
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
        except anthropic.AuthenticationError:
            raise SystemExit("Invalid or missing ANTHROPIC_API_KEY. Check your .env file.") from None
        except anthropic.APIConnectionError:
            console.print("[red]Network error talking to the API. Try again.[/red]")
            continue
        except anthropic.APIStatusError as e:
            console.print(f"[red]API error {e.status_code}: {e.message}[/red]")
            continue
        except gemini_errors.APIError as e:
            if e.code == 429:
                console.print("[yellow]Gemini free-tier limit reached. Wait a minute and try again.[/yellow]")
            else:
                console.print(f"[red]Gemini error {e.code}: {e.message}[/red]")
            continue
        except Exception as e:  # e.g. a network failure: keep the chat open
            console.print(f"[red]Request failed: {type(e).__name__}: {e}[/red]")
            continue
        console.print(Markdown(result.text))
        u = result.usage
        console.print(f"[dim]({u.api_calls} API calls, {u.input_tokens} in / {u.output_tokens} out tokens)[/dim]\n")


if __name__ == "__main__":
    main()
