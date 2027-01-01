# ShopAssist

Multi-agent e-commerce customer-support and shopping assistant. Portfolio project for AI/Agent Engineer roles.
Built in stages: hand-written agent loop for Claude and Gemini (day 1) → FastAPI + pgvector RAG (day 2) → LangGraph multi-agent (day 3) → human-in-the-loop refunds + evals (day 4) → deploy (day 5).

## Commands (PowerShell, run from repo root)
- Install deps: `uv sync`
- Start Postgres: `docker compose up -d db`
- Everything in Docker (db, migrations, API, chat page): `docker compose up -d --build`
- Migrate: `uv run alembic upgrade head`
- New migration: `uv run alembic revision --autogenerate -m "<msg>"` (review the generated file before applying)
- Seed demo data: `uv run python -m shopassist.seed`
- Embed products (search by meaning): `uv run python -m shopassist.embed_products`
- Embed policy documents (after editing `docs/policies/*.md`): `uv run python -m shopassist.embed_policies`
- Chat CLI: `uv run python -m shopassist.cli --customer 1`
- API: `uv run uvicorn shopassist.api:app --reload` (docs at http://127.0.0.1:8000/docs)
- Chat page (API must be running): `uv run streamlit run src/shopassist/ui.py` (http://localhost:8501)
- Tests: `uv run pytest` (own database `shopassist_test`, created and migrated by `tests/conftest.py`)
- Everything before sharing: `uv run python scripts/check.py` or `/check` (lint, formatting, tests; about 90 seconds)
- Run a command on the hosted database: `uv run --env-file .env.hosted <command>` (only when the user asks)
- Evals (real model, about 3 minutes on the free tier): `uv run python -m shopassist.evals` (`--runs 3`, `--case refund`, `--show`)
- Lint/format: `uv run ruff check --fix . ; uv run ruff format .`

## Layout
- `src/shopassist/config.py` – settings from `.env` (pydantic-settings)
- `src/shopassist/db.py`, `models.py` – SQLAlchemy 2.0 (sync, psycopg 3)
- `src/shopassist/tools.py` – tool JSON schemas + implementations + `execute_tool` dispatcher
- `src/shopassist/graph.py` – the LangGraph agents (supervisor, one node per specialist, tools, approval: the refund pause) and the Postgres checkpointer; used by the API and CLI
- `src/shopassist/specialists.py` – the product, order and returns agents (prompt + allowed tools) and the supervisor's prompt
- `src/shopassist/refunds.py` – refund rules in code (owner, delivered, 45 days, one request per order) and `decide_refund`
- `src/shopassist/demo.py` – the demo customers (the only ones the API accepts; plain data, the UI imports it)
- `src/shopassist/limits.py` – message limit for the whole API (`MESSAGE_LIMIT_PER_MINUTE` / `_PER_DAY`, counted in Postgres; 0 = off, as on the free Gemini key)
- `src/shopassist/alerts.py` – emails the owner (Resend) after 5 refused messages, then 10, 20, 40...; off without `RESEND_API_KEY` and `ALERT_EMAIL`
- `src/shopassist/locks.py` – one message at a time per conversation, across processes (Postgres advisory lock)
- `src/shopassist/agents/base.py` – `BaseAgent`: the hand-written agent loop (day 1 reference); `SYSTEM_PROMPT`, `MAX_TURNS` and the error types live here
- `src/shopassist/agents/anthropic_agent.py`, `gemini_agent.py` – translate to each provider's API; no loop logic here
- `src/shopassist/agents/factory.py` – `create_agent()` picks the provider from `LLM_PROVIDER`
- `src/shopassist/cli.py` – interactive REPL
- `src/shopassist/embeddings.py` – Gemini embeddings (documents vs queries); `embed_products.py` – incremental embedding script
- `README.md` – the front page for visitors; details in `docs/how-it-works.md` and `docs/running.md`; `docs/demo/` – the demo video and its preview picture
- `docs/policies/*.md` – store policies (fictional); `policies.py` – one chunk per `##` section; `embed_policies.py` – syncs `policy_chunks` with the files
- `src/shopassist/api.py` – FastAPI `/chat` and `/chat/stream` (server-sent events; the answer runs in its own thread, so it is saved even if the client leaves); conversations saved by the graph's checkpointer, owner checked per message (dev header `X-Customer-Id`); `/conversations/{id}` for the page; `/approvals` for staff
- `src/shopassist/serve.py` – starts the API on a host: migrations, then uvicorn on `PORT`
- `render.yaml` – the API on Render's free plan; `.github/workflows/check.yml` – `scripts/check.py` on every push (Render deploys `main` only if it passes)
- `fly.toml` – the chat page on Fly.io, always on (the API stays on Render); deployed by hand with `fly deploy --ha=false`
- `src/shopassist/ui.py` – Streamlit chat page; only calls the API via `chat_client.py` (no agent/DB imports in the UI); customer and conversation id are in the URL, so a refresh restores the chat
- `src/shopassist/eval_cases.py` – the eval conversations and their own customers/orders; `evals.py` – runs them against the real model and prints the pass rate
- `alembic/` – migrations; `tests/` – pytest
- `.claude/settings.json`, `.claude/hooks/` – ruff after each Python edit; `scripts/check.py` before a push or pull request

## Rules
- **Security:** the customer identity (`customer_id`) comes from the session/auth context, NEVER from model-generated tool input. Tools must scope every query to that customer.
- Staff endpoints (`/approvals`) need `require_staff` (`X-Staff-Key` = `STAFF_KEY` in `.env`), never the customer header.
- Tool results are JSON strings; failures return `is_error: true` with a message the model can act on. Never raise out of `execute_tool`.
- Validate tool input with Pydantic before touching the DB.
- Always append the model's full reply (not just text) to `history`.
- Provider errors become `AgentError` / `AgentConfigError` where the model is called (`agents/` providers, `graph.py` `_call`); the API and CLI only see those two (`ModelLimitReached` is an `AgentError` that also counts towards the alert).
- Keep the agent loop bounded (`MAX_TURNS`).
- Nothing with side effects before `interrupt()` in a node: resuming runs the node again from the top.
- Save a refund decision (`decide_refund`) before continuing the conversation; the `refunds` table is the source of truth.
- Never let Alembic manage LangGraph's `checkpoint*` tables (filtered in `alembic/env.py`).
- Tests use `tests/fakes.py` (`ScriptedModel`) instead of a real LLM.
- Commit unfinished work whenever it should be saved (start the message with `WIP:`). Run `/check` when a step is finished; a push or pull request runs it anyway.
