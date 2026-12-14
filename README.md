# ShopAssist

An AI customer-support and shopping assistant for an online store, built with Gemini or Claude, PostgreSQL and (soon) LangGraph.

> Status: **Day 1**: a hand-written agent loop with tool calling against a Postgres database.

## Quickstart

```powershell
docker compose up -d                  # Postgres 16 + pgvector on localhost:55432
uv sync                               # install dependencies
copy .env.example .env                # then put your GEMINI_API_KEY in .env
uv run alembic upgrade head           # create tables
uv run python -m shopassist.seed      # load demo catalog, customers, orders
uv run python -m shopassist.cli --customer 1
```

Try: *"Where is my order #1042?"* or *"Show me wireless headphones under $150"*.

## Choosing the model

Set `LLM_PROVIDER` in `.env`:

- `gemini` (default, free tier): needs `GEMINI_API_KEY`
- `anthropic`: needs `ANTHROPIC_API_KEY`

The loop and tools are shared (`agents/base.py`). `AnthropicAgent` and `GeminiAgent` only translate to each API's format.

## How the agent loop works (day 1)

1. Send the conversation plus the tool schemas to the model.
2. If it asks for tools, run each one and send all the results back in one message.
3. Repeat until it answers without asking for a tool, with a hard cap on iterations.

Tools never trust the model about *who* the customer is. The `customer_id` comes from the session, so a prompt like "show me order 1050" can't read another customer's order.
