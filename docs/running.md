# Running, testing and deploying ShopAssist

The short version is in the [README](../README.md). How the parts work: [how-it-works.md](how-it-works.md).

## On your computer

```powershell
docker compose up -d db               # Postgres 16 + pgvector on 127.0.0.1:5444
uv sync                               # install dependencies
copy .env.example .env                # then put your GEMINI_API_KEY in .env
uv run alembic upgrade head           # create tables
uv run python -m shopassist.seed      # load demo catalog, customers, orders
uv run python -m shopassist.embed_products   # embed products for search by meaning (needs GEMINI_API_KEY)
uv run python -m shopassist.embed_policies   # embed the policy documents in docs/policies
uv run python -m shopassist.cli --customer 1
```

Try: *"Where is my order #1042?"*, *"Show me wireless headphones under $150"* or *"Can I return opened headphones?"*.

### Everything in Docker

With `.env` filled in, one command starts the database, applies the migrations, then starts the API and the chat page:

```powershell
docker compose up -d --build
```

The page is at http://localhost:8501 and the API at http://127.0.0.1:8000/docs, open to this computer only, like the
database. A new database is empty, so load the demo data once:

```powershell
docker compose run --rm api python -m shopassist.seed
docker compose run --rm api python -m shopassist.embed_products
docker compose run --rm api python -m shopassist.embed_policies
```

- `--build` rebuilds the image after you change code. Without it, the old code runs.
- `docker compose logs -f api ui` follows the logs. `docker compose stop api ui` frees ports 8000 and 8501 again, to run
  them on your computer as in [how-it-works.md](how-it-works.md).

### Resetting the data

| Goal | Commands |
|---|---|
| Reset demo products, customers and orders (also deletes refund requests) | `uv run python -m shopassist.seed` (vectors are kept: they live in separate tables) |
| Rebuild all vectors from scratch | `docker compose exec db psql -U shopassist -d shopassist -c "TRUNCATE product_embeddings, policy_chunks"`, then `embed_products` and `embed_policies` |
| Start completely fresh | `docker compose down -v` (deletes the database volume), then every Quickstart step from `docker compose up -d db` |

The tests never touch this database. They use their own, `shopassist_test`, which they create and migrate themselves.

## Tests and checks

```powershell
uv run pytest                      # the tests (needs Postgres, no API key)
uv run python scripts/check.py     # lint, formatting, then the tests (about 90 seconds)
```

Two Claude Code hooks (`.claude/settings.json`) run on their own:

| When | What runs | If it fails |
|---|---|---|
| Claude edits a `.py` file | `ruff` fixes and formats that file | Claude is told what it couldn't fix |
| Claude pushes or opens a pull request | `scripts/check.py` | The push doesn't run |

- Commits are never checked, so unfinished work can always be saved on its branch.
- `/check` in Claude Code runs the same check whenever you want.
- The hooks only see Claude's commands. A push from your own terminal isn't checked.

## Choosing the model

Set `LLM_PROVIDER` in `.env`:

- `gemini` (default, free tier): needs `GEMINI_API_KEY`
- `anthropic`: needs `ANTHROPIC_API_KEY`

The loop and tools are shared (`agents/base.py`). `AnthropicAgent` and `GeminiAgent` only translate to each API's format.

## Leaving the demo open to anyone

| Risk | What guards against it |
|---|---|
| A visitor acts as some other customer | Only the five fictional demo customers are accepted. Any visitor can be any of them |
| Visitors use up the model's quota, or a paid key's money | `MESSAGE_LIMIT_PER_MINUTE` (4) and `MESSAGE_LIMIT_PER_DAY` (200); then `429` with `Retry-After`. 0 = no limit |
| The demo orders age out of the 45-day return window | Order dates count back from the day of seeding, and each new message moves them forward (`refresh_demo_dates`) |

The message limit is one limit for everyone together, so one visitor can use it up for the others. It is counted in
Postgres, so a restart doesn't reset it.

## Deploying it for free

Two free web services on Render (the API and the chat page, `render.yaml`) and a free Postgres on Neon.

| Step | What to do |
|---|---|
| 1. Database | On Neon, create a project with Postgres 16 or newer (the tests pass on 16 and 18) in **Singapore** (the region in `render.yaml`). Under **Connect**, turn **Connection pooling off** and copy the address |
| 2. Fill it | Put `DATABASE_URL=<that address>` in a file named `.env.hosted` (git ignores it), then run the commands below |
| 3. Services | On Render: **New > Blueprint**, pick this repository, and paste the database address and your Gemini key |
| 4. Staff key | Render generates `STAFF_KEY`. Read it under the API's **Environment** |

```powershell
uv run --env-file .env.hosted alembic upgrade head
uv run --env-file .env.hosted python -m shopassist.seed
uv run --env-file .env.hosted python -m shopassist.embed_products
uv run --env-file .env.hosted python -m shopassist.embed_policies
```

- Running `seed` again resets the online demo: it deletes all refund requests, which otherwise block their order for later
  visitors.
- GitHub Actions runs `scripts/check.py` on every push. Render deploys `main` only if it passes.
- The API brings the tables up to date when it starts (`serve.py`): the free plan has no separate step for it.
- Free services sleep after 15 minutes without visitors. With Render's limits simulated in Docker (0.1 CPU), the page took
  about half a minute to wake and the API a bit over a minute. Opening the page already wakes the API.
- A pooled database address is refused: the lock per conversation needs one connection that stays the same.
