"""Start the API on a host: bring the database tables up to date, then serve.

Run: python -m shopassist.serve   (listens on PORT, which the host sets)

Locally, docker-compose.yml has its own `migrate` service for this. Render's free plan has no such step before a
deploy. If the migration fails, the API doesn't start and the host keeps the previous version running.
"""

import os
import subprocess
import sys

import uvicorn


def main() -> None:
    # In its own process, because alembic's logging setup would switch off the app's loggers here.
    subprocess.run([sys.executable, "-m", "alembic", "upgrade", "head"], check=True)
    # 0.0.0.0: inside a container, "localhost" can't be reached from outside it.
    uvicorn.run("shopassist.api:app", host="0.0.0.0", port=int(os.environ.get("PORT", "8000")))


if __name__ == "__main__":
    main()
