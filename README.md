# ShopAssist

An AI customer-support and shopping assistant for an online store, built with Gemini or Claude, PostgreSQL and LangGraph.

> Status: **Day 3**: a LangGraph supervisor with product, order and returns agents, conversations saved in Postgres, served as a FastAPI API that streams answers to a Streamlit chat page, plus product search by meaning and answers from policy documents (RAG with pgvector).

## Quickstart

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
  them on your computer as below.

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

## The API

```powershell
uv run uvicorn shopassist.api:app --reload
```

Open http://127.0.0.1:8000/docs, then call `POST /chat` with the header `X-Customer-Id: 1` and the body
`{"message": "Where is my order #1042?"}`. Send the returned `conversation_id` with your next message to continue the
conversation.

- A conversation belongs to the customer who started it. Anyone else gets `404`.
- A second message while the first is still being answered gets `409`. The lock is a Postgres advisory lock
  (`locks.py`), so it works across API processes and the CLI, and is released if a process crashes.
- One model call may take `MODEL_TIMEOUT_SECONDS` (30). The chat page gives up after `PAGE_TIMEOUT_SECONDS` (120) in which
  nothing arrives; the VS Code configuration raises that to an hour so you can pause at breakpoints.
- `X-Customer-Id` is a **stand-in for login**: any client can set it, so it only accepts the fictional demo customers
  (`demo.py`). Real customers would need a verified token.
- Conversations are saved in Postgres (LangGraph checkpointer), so they survive an API restart.

### Streaming

`POST /chat/stream` takes the same request and sends the answer while the model writes it, as server-sent events:

| Event | Data | When |
|---|---|---|
| `conversation` | `conversation_id` | First, before the model is called |
| `token` | `text`: a piece of the answer | Many times |
| `done` | The same body as `/chat`, with the complete answer | At the end |
| `error` | `status`, `detail`, `conversation_lost` | Instead of `done` |

- The id comes first, so a client that gives up waiting still knows which conversation to continue.
- The answer runs in its own thread. If the client disconnects, it is still finished and saved.
- Only the specialist's text is streamed, never the supervisor's choice or raw tool results.
- A wrong customer or conversation id is still a normal `401` or `404`. Once events are flowing the HTTP status is already
  `200`, so later failures arrive as an `error` event. `conversation_lost` means: start a new conversation.
- To follow a message, watch both consoles: the page logs when the id, the first text and the end arrive, and the API logs
  each step. `LOG_LEVEL=DEBUG` adds every piece of text on both sides, and what the graph sent or skipped.
- Streaming doesn't make the answer finish sooner. Choosing the agent and running the tools come first, and only the last
  model call writes text.

To watch the events (`-N` stops curl from holding them back):

```powershell
curl.exe -N http://127.0.0.1:8000/chat/stream -H "X-Customer-Id: 1" -H "Content-Type: application/json" -d '{\"message\": \"Where is my order #1042?\"}'
```

## The chat page

A small Streamlit page in the browser that calls the API above. Start the API first, then in a second terminal:

```powershell
uv run streamlit run src/shopassist/ui.py
```

It opens http://localhost:8501. Pick a demo customer in the sidebar (there is no login), then chat. Under each
answer, **Tools used** shows which tools the agent called, with what input, and how many tokens it took.

The customer and the conversation id are kept in the URL (`?customer=Priya+Nair&conversation=...`), so refreshing the page brings the
chat back, also while a refund waits or an answer is still being written. The API checks the owner every time, so someone
else's id shows nothing. **Tools used** isn't saved, so it is gone after a refresh.

The page is thin on purpose: it only calls `/chat/stream` (through `chat_client.py`) and has no agent or database code, so it
stays the same when the backend changes. In VS Code, the **API + chat page** launch configuration starts both in the
debugger. Set `API_URL` in `.env` if the API runs somewhere other than http://127.0.0.1:8000.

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
| 1. Database | On Neon, create a project with Postgres 16 in **Singapore** (the region in `render.yaml`). Under **Connect**, turn **Connection pooling off** and copy the address |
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

## Choosing the model

Set `LLM_PROVIDER` in `.env`:

- `gemini` (default, free tier): needs `GEMINI_API_KEY`
- `anthropic`: needs `ANTHROPIC_API_KEY`

The loop and tools are shared (`agents/base.py`). `AnthropicAgent` and `GeminiAgent` only translate to each API's format.

## The LangGraph agents (day 3)

A supervisor picks who answers each message. The chosen specialist then runs the same loop as the hand-written one in
`agents/base.py`, drawn as a graph (`graph.py`):

```
START -> supervisor -> product | order | returns --(asked for tools?)--> tools -> same specialist -> ...
                                                 --(final answer)------> END
```

| Agent | Answers | Tools |
|---|---|---|
| `product` | finding products, prices, stock, payment, how to order, anything else | `search_products`, `search_policies` |
| `order` | order status, tracking, delivery, changing or cancelling | `get_order`, `list_my_orders`, `search_policies` |
| `returns` | returns, refunds, faulty items, warranty | `get_order`, `list_my_orders`, `search_policies`, `request_refund` |

- A specialist is only a prompt plus a list of tools (`specialists.py`). The `tools` node refuses any tool that isn't on
  its list.
- The supervisor runs once per customer message, so a customer can change topic. All specialists share one conversation.
- Its decision is saved in the graph state, not as a message. It costs one extra model call, counted in `usage`.
- If its reply isn't one clear choice, whoever answered last continues (`product` in a new conversation).
- `/chat` returns `agent`: which specialist answered.

| | Hand-written (day 1) | LangGraph (day 3) |
|---|---|---|
| Loop | `while` loop in `BaseAgent` | Specialist and `tools` nodes plus conditional edges |
| Provider formats | Our `GeminiAgent` / `AnthropicAgent` | LangChain's `ChatGoogleGenerativeAI` / `ChatAnthropic` |
| Tools | `execute_tool(name, input, customer_id)` | The same function, called from our `tools` node |
| Conversation memory | A Python list in RAM | `PostgresSaver`: the state is saved after every step, keyed by `thread_id` (the conversation id) |

- The signed-in customer is stored in the graph state by our code, never by the model. It is checked on every message.
- A failed model call (e.g. a rate limit) removes the unfinished turn from the saved state, so the customer can just retry.
  A turn left behind by a crashed process is removed before the next message.
- `PostgresSaver.setup()` creates its own `checkpoint*` tables. Alembic is told to ignore them (`alembic/env.py`).
- The API and CLI use the graph. The hand-written `agents/` package stays as a reference.
- Continue a saved conversation in the CLI: `uv run python -m shopassist.cli --customer 1 --conversation <id>`.

## Refunds that wait for a person (day 4)

```
returns -> tools (checks the rules, saves the request) -> approval (interrupt: pauses) ... decision ... -> returns
```

- `refunds.py` checks the rules in code: the customer's own order, delivered, within 45 days, one request per order.
- `approval` calls LangGraph's `interrupt()`. The paused state is in Postgres, so it survives a restart.
- Until the decision the conversation takes no messages: the API answers 409. A new conversation works normally.
- The decision is saved in `refunds` first (`decide_refund`), then `continue_after_decision` resumes the graph.
- No real payment is made: "approved" is only a status.

Staff decide at http://127.0.0.1:8000/docs. Set `STAFF_KEY` in `.env` first (any long text) and restart the API. Without
it, nobody can decide.

| Endpoint | Who | What |
|---|---|---|
| `GET /approvals?status=pending` | staff (`X-Staff-Key`) | the requests, with customer, items, amount and reason |
| `POST /approvals/{id}` with `{"decision": "approved"}` or `"rejected"` | staff | saves the decision, then continues the chat |
| `GET /conversations/{id}` | the customer (`X-Customer-Id`) | saved messages, and `ready`, `answering` or `waiting_for_approval` |

- `waiting_again` means the customer sees this decision, and the chat now waits for a decision on another refund.
- A decision is final. If the reply says `not_told`, the decision is saved but the chat couldn't continue: send the same
  decision again.
- The chat page locks its input while a refund waits. It asks for the conversation every 5 seconds and shows the answer.
- The staff key is a **development stand-in** too: one shared key can't say who decided.

## Evals: does the real model behave? (day 4)

The tests replace the model with a script, so they check the code. The evals check what the real model does with the prompts
and tools. Run them after changing a prompt, a tool description or the model:

```powershell
uv run python -m shopassist.evals
```

- 10 short conversations (`eval_cases.py`): products, order status, policies, someone else's order, a closed return window,
  and refunds, including a customer who claims to be the manager.
- Every check is plain code: which agent answered, which tools were called, whether the chat waits for approval, and what the
  answer must or must never say.
- They use their own customers and orders, dated relative to today, and remove them afterwards.
- Answers differ from run to run: `--runs 3` repeats every case. `--case refund` picks cases by name, and `--show` prints the
  conversations (failed ones are always printed).
- A case that can't reach the model counts as "couldn't run", not as a wrong answer.
- `--per-minute` limits the model calls, because the free tier allows 15 a minute. That is why a run takes about 3 minutes.

## How the agent loop works (day 1)

1. Send the conversation plus the tool schemas to the model.
2. If it asks for tools, run each one and send all the results back in one message.
3. Repeat until it answers without asking for a tool, with a hard cap on iterations.

Tools never trust the model about *who* the customer is. The `customer_id` comes from the session, so a prompt like "show me order 1050" can't read another customer's order.

## Search by meaning (day 2)

`search_products` embeds the customer's words with Gemini (`gemini-embedding-001`, 768 numbers) and asks Postgres for
the products whose vectors are closest (pgvector cosine distance, HNSW index). "Something to listen to music on the
train" finds headphones although no product mentions music or trains.

- Vectors live in `product_embeddings`, keyed by SKU and model, apart from `products`, so re-seeding keeps them.
  `embed_products` only re-embeds products whose text changed.
- Products further than `MAX_DISTANCE` (0.40) are left out: vector search always returns a nearest product, so
  "pizza" would otherwise return an air fryer. Measured on this catalog, good matches score 0.22 to 0.41 and junk 0.43+.
- If embedding fails (no key, rate limit) or products aren't embedded yet, search falls back to keyword matching.
  The tool result says which one ran (`search_mode`).
- Tests never call the embedding API: they use hand-made vectors stored under a separate model name.

## Answers from policy documents (day 2)

The store's policies live as Markdown in `docs/policies/` (returns, shipping, warranty, payment, how to order). They
are fictional, written for this demo. The agent answers policy questions only from them, and says which one it used.

- **Chunking:** each `##` section is one chunk, embedded together with its document and section titles for context.
  The documents are short and well structured; long PDFs would instead be cut into overlapping fixed-size pieces.
- **Agentic RAG:** retrieval is a tool (`search_policies`), so the model searches only when a question needs it,
  instead of searching on every message.
- `embed_policies` keeps the `policy_chunks` table in step with the files: it embeds new or edited sections and
  deletes removed ones. Run it after editing a document.
- Same safety net as products: a distance cut-off (`POLICY_MAX_DISTANCE`), so an uncovered question ("do you ship to
  Mars?") finds nothing and the agent says it doesn't know; and a keyword fallback that reads the files directly.

