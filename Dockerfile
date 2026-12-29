# One image for everything that runs our code: the API, the chat page and the migrations.
# docker-compose.yml starts it with a different command for each.
FROM python:3.12-slim

# uv installs the exact versions in uv.lock, the same ones as on your computer.
COPY --from=ghcr.io/astral-sh/uv:0.13.13 /uv /usr/local/bin/uv

WORKDIR /app
ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never \
    UV_NO_CACHE=1 \
    PYTHONUNBUFFERED=1 \
    PATH="/app/.venv/bin:$PATH"

# Dependencies first, on their own: Docker reuses this slow layer until pyproject.toml or uv.lock changes.
COPY pyproject.toml uv.lock ./
RUN uv sync --locked --no-dev --no-install-project

# Then our code. uv installs it as a link to /app/src, so policies.py still finds /app/docs/policies.
COPY README.md alembic.ini ./
COPY .streamlit .streamlit
COPY alembic alembic
COPY docs/policies docs/policies
COPY src src
RUN uv sync --locked --no-dev

# Don't run as root: if someone breaks into the app, they get an account that can't change it.
RUN useradd --create-home app
USER app

EXPOSE 8000
# 0.0.0.0: inside a container, "localhost" can't be reached from outside it.
CMD ["uvicorn", "shopassist.api:app", "--host", "0.0.0.0", "--port", "8000"]
