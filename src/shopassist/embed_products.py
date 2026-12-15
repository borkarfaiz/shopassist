"""Compute embeddings for products that are new or whose text changed.

Run: uv run python -m shopassist.embed_products   (safe to re-run; unchanged products cost nothing)
"""

from collections.abc import Callable

from sqlalchemy import select

from shopassist.config import get_settings
from shopassist.db import get_session
from shopassist.embeddings import content_hash, embed_documents, product_text
from shopassist.logging_setup import setup_logging
from shopassist.models import Product, ProductEmbedding


def embed_products(embed: Callable[[list[str]], list[list[float]]] = embed_documents) -> int:
    """Embed what's missing or stale for the configured model. Returns how many products were embedded."""
    model = get_settings().gemini_embedding_model
    with get_session() as s:
        products = s.scalars(select(Product).order_by(Product.id)).all()
        existing = s.scalars(select(ProductEmbedding).where(ProductEmbedding.model == model))
        stored = {e.sku: e.content_hash for e in existing}

        todo = []
        for p in products:
            text = product_text(p.name, p.category, p.description)
            digest = content_hash(text)
            if stored.get(p.sku) != digest:
                todo.append((p.sku, text, digest))
        if not todo:
            return 0

        vectors = embed([text for _, text, _ in todo])  # one API call per 100 products
        for (sku, _, digest), vector in zip(todo, vectors, strict=True):
            s.merge(ProductEmbedding(sku=sku, model=model, content_hash=digest, embedding=vector))
    return len(todo)


if __name__ == "__main__":
    setup_logging()
    count = embed_products()
    print(f"Embedded {count} product(s) with {get_settings().gemini_embedding_model}." if count else "All up to date.")
