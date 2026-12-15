"""add product embeddings

Revision ID: 4db51b96fbc6
Revises: 378960641c05
Create Date: 2026-12-15 13:49:56.043103

Autogenerate missed two things, fixed by hand: the pgvector import, and the vector index.
"""

from collections.abc import Sequence

import sqlalchemy as sa
from pgvector.sqlalchemy import Vector

from alembic import op

# revision identifiers, used by Alembic.
revision: str = "4db51b96fbc6"
down_revision: str | Sequence[str] | None = "378960641c05"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    # The Docker image ships pgvector, but a fresh database (e.g. a hosted one) must enable it.
    op.execute("CREATE EXTENSION IF NOT EXISTS vector")
    op.create_table(
        "product_embeddings",
        sa.Column("sku", sa.String(length=40), nullable=False),
        sa.Column("model", sa.String(length=80), nullable=False),
        sa.Column("content_hash", sa.String(length=64), nullable=False),
        sa.Column("embedding", Vector(768), nullable=False),
        sa.PrimaryKeyConstraint("sku", "model"),
    )
    # HNSW: an approximate nearest-neighbour index for cosine distance (the <=> operator).
    # With 20 products Postgres will just scan the table; the index matters at thousands of rows.
    op.create_index(
        "ix_product_embeddings_embedding",
        "product_embeddings",
        ["embedding"],
        postgresql_using="hnsw",
        postgresql_ops={"embedding": "vector_cosine_ops"},
    )


def downgrade() -> None:
    op.drop_index("ix_product_embeddings_embedding", table_name="product_embeddings")
    op.drop_table("product_embeddings")
