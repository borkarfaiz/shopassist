---
name: check
description: Run lint, formatting and all the tests, and report the result. Use when a step or feature is finished, or when the user asks whether the code is ready.
---

Run this from the repo root (about 90 seconds; it needs Postgres):

```
uv run --no-sync python scripts/check.py
```

- If it passes, say so in one line with the number of tests.
- If it fails, show what failed and explain the likely cause. Don't fix anything until the user agrees, and never change or
  skip a test only to make it pass.
- If Postgres isn't running, say so and suggest `docker compose up -d db`.
