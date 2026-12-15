"""Search by meaning, with hand-made vectors instead of real embeddings.

Each fake vector points along one axis. Two products on the same axis mean "the same thing";
products on different axes are unrelated (cosine distance 1). Fake vectors are stored under their
own model name and deleted afterwards, so the real ones are never touched.
"""

import json
import math

import pytest
from sqlalchemy import delete, select

from shopassist import embeddings
from shopassist.config import get_settings
from shopassist.db import get_session
from shopassist.embed_products import embed_products
from shopassist.models import EMBEDDING_DIM, Product, ProductEmbedding
from shopassist.seed import seed
from shopassist.tools import execute_tool

FAKE_MODEL = "test-fake-embeddings"


def axis(*weights: float) -> list[float]:
    """A vector with the given weights on the first axes, scaled to length 1."""
    norm = math.sqrt(sum(w * w for w in weights))
    return [w / norm for w in weights] + [0.0] * (EMBEDDING_DIM - len(weights))


HEADPHONES = axis(1)  # "listening to music"
ALMOST_HEADPHONES = axis(0.9, 0.1)  # very close to it
KITCHEN = axis(0, 1)  # unrelated
NOTHING_STORED_HERE = axis(0, 0, 1)


@pytest.fixture(autouse=True)
def fake_model(monkeypatch):
    seed()
    monkeypatch.setattr(get_settings(), "gemini_embedding_model", FAKE_MODEL)
    yield
    with get_session() as s:
        s.execute(delete(ProductEmbedding).where(ProductEmbedding.model == FAKE_MODEL))


def store(vectors: dict[str, list[float]]) -> None:
    with get_session() as s:
        for sku, vector in vectors.items():
            s.merge(ProductEmbedding(sku=sku, model=FAKE_MODEL, content_hash="test", embedding=vector))


def search(monkeypatch, query_vector, **tool_input):
    monkeypatch.setattr(embeddings, "embed_query", lambda text: query_vector)
    output, is_error = execute_tool("search_products", {"query": "something to listen to", **tool_input}, 1)
    assert not is_error, output
    return json.loads(output)


def names(data) -> list[str]:
    return [p["name"] for p in data["results"]]


def test_closest_meaning_comes_first_and_unrelated_is_left_out(monkeypatch):
    store({"AUD-001": HEADPHONES, "AUD-005": ALMOST_HEADPHONES, "HOM-003": KITCHEN})
    data = search(monkeypatch, HEADPHONES)
    assert data["search_mode"] == "meaning"
    assert names(data) == ["Pulse ANC Wireless Headphones", "Aurora Premium ANC Headphones"]


def test_price_and_category_filters_still_apply(monkeypatch):
    store({"AUD-001": HEADPHONES, "AUD-005": ALMOST_HEADPHONES})
    assert names(search(monkeypatch, HEADPHONES, max_price=150)) == ["Pulse ANC Wireless Headphones"]
    assert names(search(monkeypatch, HEADPHONES, category="home")) == []


def test_nothing_close_enough_returns_no_results(monkeypatch):
    # Vector search always has a "nearest" product. The distance cut-off stops it returning junk.
    store({"AUD-001": HEADPHONES, "HOM-003": KITCHEN})
    data = search(monkeypatch, NOTHING_STORED_HERE)
    assert data["search_mode"] == "meaning"
    assert data["results"] == []


def test_falls_back_to_keywords_when_embedding_fails(monkeypatch):
    store({"AUD-001": HEADPHONES})

    def unavailable(text):
        raise embeddings.EmbeddingError("free-tier limit")

    monkeypatch.setattr(embeddings, "embed_query", unavailable)
    output, _ = execute_tool("search_products", {"query": "headphones"}, 1)
    data = json.loads(output)
    assert data["search_mode"] == "keyword"
    assert "Pulse ANC Wireless Headphones" in names(data)


def test_falls_back_to_keywords_when_products_are_not_embedded_yet(monkeypatch):
    data = search(monkeypatch, HEADPHONES, query="headphones")
    assert data["search_mode"] == "keyword"
    assert "Pulse ANC Wireless Headphones" in names(data)


def test_embed_products_only_embeds_new_or_changed_products():
    calls: list[list[str]] = []

    def fake_embed(texts):
        calls.append(texts)
        return [HEADPHONES for _ in texts]

    product_count = len(seed_skus())
    assert embed_products(embed=fake_embed) == product_count  # first run: everything
    assert embed_products(embed=fake_embed) == 0  # nothing changed: no API call
    assert len(calls) == 1

    with get_session() as s:
        s.scalars(select(Product).where(Product.sku == "AUD-001")).one().description += " Now in blue."
    assert embed_products(embed=fake_embed) == 1  # only the changed product
    assert "Now in blue." in calls[-1][0]


def seed_skus() -> list[str]:
    with get_session() as s:
        return list(s.scalars(select(Product.sku)))
