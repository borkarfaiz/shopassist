"""Answering from policy documents: chunking, embedding, and the search_policies tool.

Like test_search.py, vectors are hand-made (one axis = one topic) and stored under a fake model
name, so no test calls the embedding API or touches the real vectors.
"""

import json
import math

import pytest
from sqlalchemy import delete, select

from shopassist import embeddings
from shopassist.config import get_settings
from shopassist.db import get_session
from shopassist.embed_policies import embed_policies
from shopassist.models import EMBEDDING_DIM, PolicyChunk
from shopassist.policies import Chunk, chunk_markdown, load_chunks
from shopassist.tools import TOOLS, execute_tool

FAKE_MODEL = "test-fake-embeddings"


def axis(*weights: float) -> list[float]:
    norm = math.sqrt(sum(w * w for w in weights))
    return [w / norm for w in weights] + [0.0] * (EMBEDDING_DIM - len(weights))


RETURNS = axis(1)
ALMOST_RETURNS = axis(0.9, 0.1)
SHIPPING = axis(0, 1)
UNRELATED = axis(0, 0, 1)


@pytest.fixture(autouse=True)
def fake_model(monkeypatch):
    monkeypatch.setattr(get_settings(), "gemini_embedding_model", FAKE_MODEL)
    yield
    with get_session() as s:
        s.execute(delete(PolicyChunk).where(PolicyChunk.model == FAKE_MODEL))


def store(rows: dict[tuple[str, str], list[float]]) -> None:
    """rows: {(section, text): vector}, all in one test document."""
    with get_session() as s:
        for (section, text), vector in rows.items():
            s.merge(
                PolicyChunk(
                    chunk_id=f"test#{section}",
                    model=FAKE_MODEL,
                    document="Test policy",
                    section=section,
                    content=text,
                    content_hash="test",
                    embedding=vector,
                )
            )


def search(monkeypatch, query_vector, query="can I return this?"):
    monkeypatch.setattr(embeddings, "embed_query", lambda text: query_vector)
    output, is_error = execute_tool("search_policies", {"query": query}, 1)
    assert not is_error, output
    return json.loads(output)


def sections(data) -> list[str]:
    return [r["section"] for r in data["results"]]


# ---------------------------------------------------------------- chunking
def test_markdown_is_split_into_one_chunk_per_section():
    chunks = chunk_markdown(
        "returns",
        "# Returns and refunds\n\n## Return window\nWithin 30 days.\n\n## Refunds\nTo your card.\nIn 5 days.\n",
    )
    assert chunks == [
        Chunk("returns#return-window", "Returns and refunds", "Return window", "Within 30 days."),
        Chunk("returns#refunds", "Returns and refunds", "Refunds", "To your card.\nIn 5 days."),
    ]


def test_text_before_the_first_section_is_kept_as_an_overview():
    chunks = chunk_markdown("faq", "# FAQ\nRead this first.\n\n## Delivery\nFast.\n")
    assert [(c.section, c.text) for c in chunks] == [("Overview", "Read this first."), ("Delivery", "Fast.")]


def test_embedded_text_includes_document_and_section_for_context():
    chunk = Chunk("returns#refunds", "Returns and refunds", "Refunds", "To your card.")
    assert chunk.embed_text == "Returns and refunds\nRefunds\nTo your card."


def test_the_real_policy_documents_load():
    chunks = load_chunks()
    documents = {c.document for c in chunks}
    assert {"Returns and refunds", "Shipping and delivery", "Warranty", "Payment", "How to order"} <= documents
    assert len({c.chunk_id for c in chunks}) == len(chunks)  # ids are unique
    assert all(c.text for c in chunks)


# ---------------------------------------------------------------- embedding
def test_embed_policies_only_embeds_new_or_changed_chunks_and_removes_deleted_ones():
    calls: list[list[str]] = []

    def fake_embed(texts):
        calls.append(texts)
        return [RETURNS for _ in texts]

    window = Chunk("t#window", "T", "Window", "30 days.")
    refunds = Chunk("t#refunds", "T", "Refunds", "5 days.")

    assert embed_policies(embed=fake_embed, chunks=[window, refunds]) == (2, 0)  # first run: everything
    assert embed_policies(embed=fake_embed, chunks=[window, refunds]) == (0, 0)  # unchanged: no API call
    assert len(calls) == 1

    changed = Chunk("t#window", "T", "Window", "60 days.")
    assert embed_policies(embed=fake_embed, chunks=[changed, refunds]) == (1, 0)  # only the edited section
    assert calls[-1] == [changed.embed_text]

    assert embed_policies(embed=fake_embed, chunks=[changed]) == (0, 1)  # a deleted section disappears
    with get_session() as s:
        stored = s.scalars(select(PolicyChunk.chunk_id).where(PolicyChunk.model == FAKE_MODEL)).all()
    assert stored == ["t#window"]


# ---------------------------------------------------------------- the search_policies tool
def test_search_policies_is_offered_to_the_model():
    assert "search_policies" in [t["name"] for t in TOOLS]


def test_closest_sections_come_first_with_their_source(monkeypatch):
    store(
        {
            ("Return window", "30 days from delivery."): RETURNS,
            ("Opened items", "Opened items within 30 days."): ALMOST_RETURNS,
            ("Delivery times", "3 to 5 business days."): SHIPPING,
        }
    )
    data = search(monkeypatch, RETURNS)
    assert data["search_mode"] == "meaning"
    assert sections(data) == ["Return window", "Opened items"]
    assert data["results"][0] == {
        "document": "Test policy",
        "section": "Return window",
        "text": "30 days from delivery.",
    }


def test_nothing_close_enough_returns_no_results(monkeypatch):
    # A question the documents don't cover ("do you have a loyalty programme?") must come back empty,
    # so the agent says it doesn't know instead of stretching an unrelated section.
    store({("Return window", "30 days."): RETURNS, ("Delivery times", "3 to 5 days."): SHIPPING})
    data = search(monkeypatch, UNRELATED)
    assert data["search_mode"] == "meaning"
    assert data["results"] == []


def test_falls_back_to_keywords_in_the_documents_when_embedding_fails(monkeypatch):
    def unavailable(text):
        raise embeddings.EmbeddingError("free-tier limit")

    monkeypatch.setattr(embeddings, "embed_query", unavailable)
    output, _ = execute_tool("search_policies", {"query": "refund to my card"}, 1)
    data = json.loads(output)
    assert data["search_mode"] == "keyword"
    assert "Refunds" in sections(data)


def test_the_policy_text_says_the_chat_can_request_refunds():
    [chat] = [c for c in load_chunks() if c.section == "What the ShopAssist chat can do"]
    assert "can also request a refund" in chat.text and "issue refunds" not in chat.text


def test_falls_back_to_keywords_when_policies_are_not_embedded_yet(monkeypatch):
    data = search(monkeypatch, RETURNS, query="express delivery cost")
    assert data["search_mode"] == "keyword"
    assert "Shipping costs" in sections(data)
