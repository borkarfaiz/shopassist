# ShopAssist

An AI customer-support and shopping assistant for an online store, built with Gemini or Claude, PostgreSQL and (soon) LangGraph.

> Status: **Day 2 (in progress)**: the hand-written agent loop, now also served as a FastAPI `/chat` API.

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

## The API

```powershell
uv run uvicorn shopassist.api:app --reload
```

Open http://127.0.0.1:8000/docs, then call `POST /chat` with the header `X-Customer-Id: 1` and the body
`{"message": "Where is my order #1042?"}`. Send the returned `conversation_id` with your next message to continue the
conversation.

- A conversation belongs to the customer who started it. Anyone else gets `404`.
- A second message while the first is still being answered gets `409`.
- `X-Customer-Id` is a **development stand-in for login**: any client can set it. It will be replaced by a verified token.
- Conversations live in server memory, so a restart forgets them. Day 3 moves them to Postgres.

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
