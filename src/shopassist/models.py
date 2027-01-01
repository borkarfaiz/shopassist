from datetime import datetime
from decimal import Decimal

from pgvector.sqlalchemy import Vector
from sqlalchemy import ForeignKey, Index, Numeric, String, Text, UniqueConstraint, func
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship

EMBEDDING_DIM = 768  # Gemini can return 3072, 1536 or 768 numbers; 768 is smaller and still accurate


class Base(DeclarativeBase):
    pass


class Customer(Base):
    __tablename__ = "customers"

    id: Mapped[int] = mapped_column(primary_key=True)
    name: Mapped[str] = mapped_column(String(120))
    email: Mapped[str] = mapped_column(String(200), unique=True)

    orders: Mapped[list["Order"]] = relationship(back_populates="customer")


class Product(Base):
    __tablename__ = "products"

    id: Mapped[int] = mapped_column(primary_key=True)
    sku: Mapped[str] = mapped_column(String(40), unique=True)
    name: Mapped[str] = mapped_column(String(200))
    category: Mapped[str] = mapped_column(String(60), index=True)
    description: Mapped[str] = mapped_column(Text)
    price: Mapped[Decimal] = mapped_column(Numeric(10, 2))
    stock: Mapped[int]


class Order(Base):
    __tablename__ = "orders"

    id: Mapped[int] = mapped_column(primary_key=True)
    customer_id: Mapped[int] = mapped_column(ForeignKey("customers.id"), index=True)
    # placed | shipped | delivered | cancelled | returned
    status: Mapped[str] = mapped_column(String(20))
    total: Mapped[Decimal] = mapped_column(Numeric(10, 2))
    created_at: Mapped[datetime]
    shipped_at: Mapped[datetime | None]
    delivered_at: Mapped[datetime | None]
    carrier: Mapped[str | None] = mapped_column(String(40))
    tracking_number: Mapped[str | None] = mapped_column(String(60))

    customer: Mapped[Customer] = relationship(back_populates="orders")
    items: Mapped[list["OrderItem"]] = relationship(back_populates="order")


class OrderItem(Base):
    __tablename__ = "order_items"

    id: Mapped[int] = mapped_column(primary_key=True)
    order_id: Mapped[int] = mapped_column(ForeignKey("orders.id"), index=True)
    product_id: Mapped[int] = mapped_column(ForeignKey("products.id"))
    quantity: Mapped[int]
    unit_price: Mapped[Decimal] = mapped_column(Numeric(10, 2))

    order: Mapped[Order] = relationship(back_populates="items")
    product: Mapped[Product] = relationship()


class Refund(Base):
    """A customer's request to refund a whole order. A person approves or rejects it.

    No real payment is made: "approved" is only a status.
    """

    __tablename__ = "refunds"
    __table_args__ = (
        # At most one request per order, enforced by Postgres even if two requests arrive at once.
        # Named, because refunds.py recognises the error by this name.
        UniqueConstraint("order_id", name="uq_refunds_order_id"),
    )

    id: Mapped[int] = mapped_column(primary_key=True)
    order_id: Mapped[int] = mapped_column(ForeignKey("orders.id"))
    amount: Mapped[Decimal] = mapped_column(Numeric(10, 2))  # copied from the order, never from the model
    reason: Mapped[str] = mapped_column(Text)  # in the customer's words, for the person deciding
    status: Mapped[str] = mapped_column(String(20), default="pending")  # pending | approved | rejected
    conversation_id: Mapped[str] = mapped_column(String(64))  # the paused conversation to continue once decided
    created_at: Mapped[datetime] = mapped_column(server_default=func.now())
    decided_at: Mapped[datetime | None]

    order: Mapped[Order] = relationship()


class MessageLog(Base):
    """One row per chat message of the last day, for the message limit (limits.py). Only the time is kept."""

    __tablename__ = "message_log"

    id: Mapped[int] = mapped_column(primary_key=True)
    created_at: Mapped[datetime] = mapped_column(server_default=func.now(), index=True)


class RefusalCount(Base):
    """How many messages were refused because of a limit, and when to email the owner next (alerts.py)."""

    __tablename__ = "refusal_counts"

    reason: Mapped[str] = mapped_column(String(20), primary_key=True)  # model | own: whose limit it was
    refused: Mapped[int]
    alert_at: Mapped[int]  # the next email is sent when `refused` gets here
    since: Mapped[datetime]
    last_at: Mapped[datetime]


class ProductEmbedding(Base):
    """A product's meaning as a vector, for search by meaning.

    Kept apart from `products` on purpose: the seed script wipes `products`, and embeddings cost
    API calls to rebuild. Joined on `sku`, with no foreign key, so wiping products leaves these alone.
    """

    __tablename__ = "product_embeddings"
    __table_args__ = (
        # Approximate nearest-neighbour index for cosine distance, so search stays fast with many products.
        Index(
            "ix_product_embeddings_embedding",
            "embedding",
            postgresql_using="hnsw",
            postgresql_ops={"embedding": "vector_cosine_ops"},
        ),
    )

    sku: Mapped[str] = mapped_column(String(40), primary_key=True)
    # Part of the key: vectors from different models can't be compared, so each model keeps its own.
    model: Mapped[str] = mapped_column(String(80), primary_key=True)
    content_hash: Mapped[str] = mapped_column(String(64))  # re-embed only when the product text changes
    embedding: Mapped[list[float]] = mapped_column(Vector(EMBEDDING_DIM))


class PolicyChunk(Base):
    """One section of a policy document (docs/policies/*.md), with its meaning as a vector.

    The text is stored too, so search can answer straight from the database. The Markdown files
    stay the source of truth: embed_policies keeps this table in step with them.
    """

    __tablename__ = "policy_chunks"
    __table_args__ = (
        Index(
            "ix_policy_chunks_embedding",
            "embedding",
            postgresql_using="hnsw",
            postgresql_ops={"embedding": "vector_cosine_ops"},
        ),
    )

    chunk_id: Mapped[str] = mapped_column(String(200), primary_key=True)  # e.g. "returns#refunds"
    model: Mapped[str] = mapped_column(String(80), primary_key=True)  # same reason as ProductEmbedding
    document: Mapped[str] = mapped_column(String(200))  # e.g. "Returns and refunds"
    section: Mapped[str] = mapped_column(String(200))  # e.g. "Refunds"
    content: Mapped[str] = mapped_column(Text)
    content_hash: Mapped[str] = mapped_column(String(64))
    embedding: Mapped[list[float]] = mapped_column(Vector(EMBEDDING_DIM))
