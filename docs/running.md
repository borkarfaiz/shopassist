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
| Visitors use up a paid key's money | `MESSAGE_LIMIT_PER_MINUTE` and `MESSAGE_LIMIT_PER_DAY`; then `429` with `Retry-After`. Both are 0 (off) while the key is free: set them before turning on billing |
| Visitors use up the free quota | Nothing stops them. They see a message that the demo has reached its limit, and you get [an email](#email-alerts) |
| The demo orders age out of the 45-day return window | Order dates count back from the day of seeding, and each new message moves them forward (`refresh_demo_dates`) |

When it is on, the message limit is one limit for everyone together, so one visitor can use it up for the others. It is counted in
Postgres, so a restart doesn't reset it.

### Email alerts

`alerts.py` emails you when messages are refused because a limit is reached (the model's or our own): after 5 refusals, then
10, 20, 40 and so on. After a day without refusals it starts at 5 again. It is off until both settings are there.

1. Sign up at [Resend](https://resend.com) (free: 100 emails a day) and make an API key that may only send.
2. Set `RESEND_API_KEY` and `ALERT_EMAIL` on the host (on Render: the API's **Environment**). `ALERT_EMAIL` has to be the
   address of your Resend account: without a domain of your own, Resend delivers to no other.
3. To try it from your computer, put both in `.env` and run `uv run python -m shopassist.alerts`.

## Deploying it for free

The API on Render (`render.yaml`), the chat page on Fly.io (`fly.toml`) and Postgres on Neon.

| Step | What to do |
|---|---|
| 1. Database | On Neon, create a project with Postgres 16 or newer (the tests pass on 16 and 18) in **Singapore** (the region in `render.yaml`). Under **Connect**, turn **Connection pooling off** and copy the address |
| 2. Fill it | Put `DATABASE_URL=<that address>` in a file named `.env.hosted` (git ignores it), then run the commands below |
| 3. API | On Render: **New > Blueprint**, pick this repository, and paste the database address and your Gemini key |
| 4. Staff key | Render generates `STAFF_KEY`. Read it under the API's **Environment** |
| 5. Chat page | On Fly.io: see [below](#the-chat-page-on-flyio) |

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
- The free API sleeps after 15 minutes without visitors. Measured online, it took 40 to 50 seconds to wake.
- Render sometimes answers the first calls to a sleeping service with a 502 error instead of waking it. The page handles
  that for the API: it calls `/health` until the API answers, and shows "Waking up the demo server" meanwhile. Nothing
  could do that for the page itself, so the page runs on Fly.io, where it doesn't sleep.
- A pooled database address is refused: the lock per conversation needs one connection that stays the same.

### The chat page on Fly.io

`fly.toml` runs only the chat page, always on, so the first click always opens it. It needs no secrets: the page only calls
the API, which stays on Render.

| Step | What to do |
|---|---|
| 1. Account | Sign up at fly.io and add a card. Without one, Fly.io stops the page after 5 minutes |
| 2. Tool | Install `flyctl`: `powershell -Command "iwr https://fly.io/install.ps1 -useb \| iex"`, then open a new terminal |
| 3. Settings | In `fly.toml`, set `app` (the name must be free) and `API_URL` (your API's address on Render) |
| 4. Deploy | Run the commands below. The page is then at `https://<app>.fly.dev` |

```powershell
fly auth login
fly config validate --strict
fly apps create shopassist-demo
fly deploy --ha=false
```

- `--ha=false` matters: without it, Fly.io starts two machines and charges for both.
- **Cost:** the free plan includes $5 of usage a month. One 512 MB machine in Singapore should use about $4.70 of it
  (calculated from the price list). Above $5, Fly.io charges for the whole month, so don't run the API there too.
- A push to `main` doesn't update this page. Run `fly deploy --ha=false` again after changing it.
