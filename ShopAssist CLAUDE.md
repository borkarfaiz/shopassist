# ShopAssist

Multi-agent e-commerce customer-support and shopping assistant. Portfolio project for AI/Agent Engineer roles.
Built in stages: hand-written agent loop for Claude and Gemini (day 1) → FastAPI + pgvector RAG (day 2) → LangGraph multi-agent (day 3) → human-in-the-loop refunds + evals (day 4) → deploy (day 5).

## Commands (PowerShell, run from repo root)
- Install deps: `uv sync`
- Start Postgres: `docker compose up -d`
- Migrate: `uv run alembic upgrade head`
- New migration: `uv run alembic revision --autogenerate -m "<msg>"` (review the generated file before applying)
- Seed demo data: `uv run python -m shopassist.seed`
- Embed products (search by meaning): `uv run python -m shopassist.embed_products`
- Embed policy documents (after editing `docs/policies/*.md`): `uv run python -m shopassist.embed_policies`
- Chat CLI: `uv run python -m shopassist.cli --customer 1`
- API: `uv run uvicorn shopassist.api:app --reload` (docs at http://127.0.0.1:8000/docs)
- Chat page (API must be running): `uv run streamlit run src/shopassist/ui.py` (http://localhost:8501)
- Tests: `uv run pytest`
- Lint/format: `uv run ruff check --fix . ; uv run ruff format .`

## Layout
- `src/shopassist/config.py` – settings from `.env` (pydantic-settings)
- `src/shopassist/db.py`, `models.py` – SQLAlchemy 2.0 (sync, psycopg 3)
- `src/shopassist/tools.py` – tool JSON schemas + implementations + `execute_tool` dispatcher
- `src/shopassist/agents/base.py` – `BaseAgent`: the hand-written agent loop, shared by all providers
- `src/shopassist/agents/anthropic_agent.py`, `gemini_agent.py` – translate to each provider's API; no loop logic here
- `src/shopassist/agents/factory.py` – `create_agent()` picks the provider from `LLM_PROVIDER`
- `src/shopassist/cli.py` – interactive REPL
- `src/shopassist/embeddings.py` – Gemini embeddings (documents vs queries); `embed_products.py` – incremental embedding script
- `docs/policies/*.md` – store policies (fictional); `policies.py` – one chunk per `##` section; `embed_policies.py` – syncs `policy_chunks` with the files
- `src/shopassist/api.py` – FastAPI `/chat`; in-memory conversations per customer (dev header `X-Customer-Id`)
- `src/shopassist/ui.py` – Streamlit chat page; only calls the API via `chat_client.py` (no agent/DB imports in the UI)
- `alembic/` – migrations; `tests/` – pytest

## Rules
- **Security:** the customer identity (`customer_id`) comes from the session/auth context, NEVER from model-generated tool input. Tools must scope every query to that customer.
- Tool results are JSON strings; failures return `is_error: true` with a message the model can act on. Never raise out of `execute_tool`.
- Validate tool input with Pydantic before touching the DB.
- Always append the model's full reply (not just text) to `history`.
- Provider SDK errors become `AgentError` / `AgentConfigError` inside the provider's agent; code outside `agents/` never imports a provider SDK.
- Keep the agent loop bounded (`MAX_TURNS`).
- Run `uv run ruff check .` and `uv run pytest` before committing.
