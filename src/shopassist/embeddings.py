"""Turn text into vectors (embeddings) with Gemini, for search by meaning.

Texts with similar meaning get vectors that point in similar directions, even with no words in common:
"something for music on the train" lands near "over-ear headphones with noise cancelling".

Gemini embeds the two sides of a search differently, so always use the matching function:
- embed_documents: the things being searched (products, policy documents)
- embed_query:     what the customer typed
"""

import hashlib
import logging
import time
from functools import lru_cache

from google import genai
from google.genai import errors, types

from shopassist.config import get_settings
from shopassist.models import EMBEDDING_DIM

BATCH_SIZE = 100  # the most texts Gemini embeds in one request

log = logging.getLogger(__name__)


class EmbeddingError(Exception):
    """The embedding API failed (no key, rate limit, network). Callers can fall back to keyword search."""


def embed_documents(texts: list[str]) -> list[list[float]]:
    vectors: list[list[float]] = []
    for start in range(0, len(texts), BATCH_SIZE):
        vectors += _embed(texts[start : start + BATCH_SIZE], "RETRIEVAL_DOCUMENT")
    return vectors


def embed_query(text: str) -> list[float]:
    return _embed([text], "RETRIEVAL_QUERY")[0]


def product_text(name: str, category: str, description: str) -> str:
    """The text we embed for a product. Change it, and every product gets re-embedded."""
    return f"{name}\nCategory: {category}\n{description}"


def content_hash(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


@lru_cache
def _client() -> genai.Client:
    key = get_settings().gemini_api_key
    if not key or not key.get_secret_value():
        raise EmbeddingError("GEMINI_API_KEY is missing, so search by meaning is unavailable.")
    return genai.Client(api_key=key.get_secret_value())


def _embed(texts: list[str], task_type: str) -> list[list[float]]:
    model = get_settings().gemini_embedding_model
    started = time.perf_counter()
    try:
        response = _client().models.embed_content(
            model=model,
            contents=texts,
            config=types.EmbedContentConfig(task_type=task_type, output_dimensionality=EMBEDDING_DIM),
        )
    except errors.APIError as e:
        raise EmbeddingError(f"Embedding failed ({e.code}): {e.message}") from e
    vectors = [e.values for e in response.embeddings or []]
    # Some models merge several inputs into one vector; that would silently pair texts with wrong vectors.
    if len(vectors) != len(texts) or any(not v for v in vectors):
        raise EmbeddingError(f"Expected {len(texts)} vectors, got {len(vectors)}")
    log.info(
        "Gemini embedded %d text(s) as %s with %s: %d numbers each, %.0f ms",
        len(texts),
        task_type,
        model,
        len(vectors[0]),
        (time.perf_counter() - started) * 1000,
    )
    return vectors
