"""Keep the policy_chunks table in step with docs/policies/*.md.

Embeds sections that are new or edited, and deletes sections that were removed from the documents.

Run: uv run python -m shopassist.embed_policies   (safe to re-run; unchanged sections cost nothing)
"""

import logging
from collections.abc import Callable

from sqlalchemy import delete, select

from shopassist.config import get_settings
from shopassist.db import get_session
from shopassist.embeddings import content_hash, embed_documents
from shopassist.logging_setup import setup_logging
from shopassist.models import PolicyChunk
from shopassist.policies import Chunk, load_chunks

# Not __name__: run with `python -m`, that is "__main__", which is outside "shopassist" and would be hidden.
log = logging.getLogger("shopassist.embed_policies")


def embed_policies(
    embed: Callable[[list[str]], list[list[float]]] = embed_documents,
    chunks: list[Chunk] | None = None,
) -> tuple[int, int]:
    """Returns (sections embedded, sections removed) for the configured embedding model."""
    model = get_settings().gemini_embedding_model
    chunks = load_chunks() if chunks is None else chunks
    with get_session() as s:
        stored = dict(
            s.execute(select(PolicyChunk.chunk_id, PolicyChunk.content_hash).where(PolicyChunk.model == model)).all()
        )

        todo = [c for c in chunks if stored.get(c.chunk_id) != content_hash(c.embed_text)]
        removed = set(stored) - {c.chunk_id for c in chunks}
        log.info("%d section(s) in the documents: %d new or edited, %d removed", len(chunks), len(todo), len(removed))

        if removed:
            s.execute(delete(PolicyChunk).where(PolicyChunk.model == model, PolicyChunk.chunk_id.in_(removed)))
        if todo:
            vectors = embed([c.embed_text for c in todo])
            for c, vector in zip(todo, vectors, strict=True):
                s.merge(
                    PolicyChunk(
                        chunk_id=c.chunk_id,
                        model=model,
                        document=c.document,
                        section=c.section,
                        content=c.text,
                        content_hash=content_hash(c.embed_text),
                        embedding=vector,
                    )
                )
    return len(todo), len(removed)


if __name__ == "__main__":
    setup_logging()
    embedded, removed = embed_policies()
    model = get_settings().gemini_embedding_model
    print(
        f"Embedded {embedded}, removed {removed} section(s) with {model}."
        if embedded or removed
        else "All up to date."
    )
