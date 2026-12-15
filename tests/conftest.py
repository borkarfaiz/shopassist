"""Shared test setup."""

import pytest

from shopassist import embeddings


@pytest.fixture(autouse=True)
def no_real_embedding_calls(monkeypatch):
    """Tests never call the embedding API: it's slow, needs a key, and uses free-tier quota.

    Search falls back to keyword matching unless a test installs a fake (see test_search.py).
    """

    def offline(texts, task_type):
        raise embeddings.EmbeddingError("Embedding API calls are disabled in tests")

    monkeypatch.setattr(embeddings, "_embed", offline)
