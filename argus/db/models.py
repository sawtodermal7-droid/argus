"""SQLAlchemy declarative models for Argus."""

from datetime import datetime, timezone
from typing import Any, Optional
from sqlalchemy import (
    DateTime,
    FetchedValue,
    ForeignKey,
    Integer,
    JSON,
    String,
    Text,
    UniqueConstraint,
)
from sqlalchemy.dialects.postgresql import TSVECTOR
from pgvector.sqlalchemy import Vector
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship


class Base(DeclarativeBase):
    """Base declarative class for all SQLAlchemy models."""
    pass


class RunStatus:
    """Allowed review run status states."""
    QUEUED = "queued"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    ENQUEUE_FAILED = "enqueue_failed"

    ALL = {QUEUED, RUNNING, COMPLETED, FAILED, ENQUEUE_FAILED}


class WebhookEvent(Base):
    """Raw record of inbound GitHub webhook deliveries.

    Stores the raw payload and headers for auditing, debugging, and layer-a
    deduplication by delivery_id.
    """

    __tablename__ = "webhook_events"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    delivery_id: Mapped[str] = mapped_column(
        String(64), unique=True, index=True, nullable=False
    )
    event_type: Mapped[str] = mapped_column(String(64), nullable=False)
    action: Mapped[Optional[str]] = mapped_column(String(64), nullable=True)
    repo_full_name: Mapped[Optional[str]] = mapped_column(String(255), nullable=True)
    payload: Mapped[dict[str, Any]] = mapped_column(JSON, nullable=False)
    received_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
        nullable=False,
    )

    review_runs: Mapped[list["ReviewRun"]] = relationship(
        "ReviewRun", back_populates="webhook_event"
    )


class ReviewRun(Base):
    """Tracks the lifecycle of an AI code review for a specific pull request commit.

    A unique constraint on (repo_full_name, pr_number, head_sha) guarantees that
    identical PR commits are not reviewed more than once (layer-b deduplication).
    """

    __tablename__ = "review_runs"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    webhook_event_id: Mapped[Optional[int]] = mapped_column(
        Integer, ForeignKey("webhook_events.id", ondelete="SET NULL"), nullable=True
    )
    repo_full_name: Mapped[str] = mapped_column(String(255), nullable=False)
    pr_number: Mapped[int] = mapped_column(Integer, nullable=False)
    head_sha: Mapped[str] = mapped_column(String(40), nullable=False)
    installation_id: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    github_review_id: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    status: Mapped[str] = mapped_column(
        String(32), default=RunStatus.QUEUED, nullable=False
    )
    attempts: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    error: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    summary: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    result: Mapped[Optional[dict[str, Any]]] = mapped_column(JSON, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
        nullable=False,
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
        onupdate=lambda: datetime.now(timezone.utc),
        nullable=False,
    )

    webhook_event: Mapped[Optional["WebhookEvent"]] = relationship(
        "WebhookEvent", back_populates="review_runs"
    )

    __table_args__ = (
        UniqueConstraint(
            "repo_full_name",
            "pr_number",
            "head_sha",
            name="uq_review_runs_repo_pr_head",
        ),
    )


class CodeChunk(Base):
    """Line-window chunk of a repository file at a specific commit.

    Indexed for hybrid search: pgvector cosine similarity and full-text search.
    On SQLite (unit tests), embedding falls back to JSON and tsv falls back to Text.
    On Postgres, tsv is a generated tsvector column with GIN index, and embedding has an HNSW index.
    """

    __tablename__ = "code_chunks"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    repo_full_name: Mapped[str] = mapped_column(
        String(255), nullable=False, index=True
    )
    commit_sha: Mapped[str] = mapped_column(
        String(40), nullable=False, index=True
    )
    path: Mapped[str] = mapped_column(String(1024), nullable=False)
    start_line: Mapped[int] = mapped_column(Integer, nullable=False)
    end_line: Mapped[int] = mapped_column(Integer, nullable=False)
    content: Mapped[str] = mapped_column(Text, nullable=False)
    embedding: Mapped[Optional[Any]] = mapped_column(
        Vector(384).with_variant(JSON, "sqlite"), nullable=True
    )
    tsv: Mapped[Optional[Any]] = mapped_column(
        TSVECTOR().with_variant(Text, "sqlite"),
        server_default=FetchedValue(),
        nullable=True,
    )

    __table_args__ = (
        UniqueConstraint(
            "repo_full_name",
            "commit_sha",
            "path",
            "start_line",
            name="uq_code_chunks_repo_commit_path_start",
        ),
    )


class IndexedCommit(Base):
    """Tracks completed repository commit indexations.

    Guarantees atomicity and idempotency: an interrupted or timed-out indexing
    run will not write an IndexedCommit record. When retried, the indexer detects
    that the commit was never marked complete, purges any orphan chunks from the
    aborted attempt, and indexes the commit completely.
    """

    __tablename__ = "indexed_commits"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    repo_full_name: Mapped[str] = mapped_column(
        String(255), nullable=False, index=True
    )
    commit_sha: Mapped[str] = mapped_column(
        String(40), nullable=False, index=True
    )
    chunk_count: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
        nullable=False,
    )

    __table_args__ = (
        UniqueConstraint(
            "repo_full_name",
            "commit_sha",
            name="uq_indexed_commits_repo_commit",
        ),
    )
