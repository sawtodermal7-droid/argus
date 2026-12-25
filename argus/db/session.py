"""Database engine and session management."""

from collections.abc import AsyncGenerator
from fastapi import Request
from sqlalchemy import text
from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)
from sqlalchemy.pool import StaticPool
from argus.db.models import Base


def create_engine_and_sessionmaker(
    database_url: str,
) -> tuple[AsyncEngine, async_sessionmaker[AsyncSession]]:
    """Create an AsyncEngine and async_sessionmaker tuned for the connection URL.

    For in-memory SQLite (used during unit testing), StaticPool ensures all
    sessions share the same in-memory database across async tasks.
    """
    is_sqlite = database_url.startswith("sqlite")
    connect_args = {"check_same_thread": False} if is_sqlite else {}
    poolclass = StaticPool if (is_sqlite and ":memory:" in database_url) else None

    kwargs = {"connect_args": connect_args}
    if poolclass:
        kwargs["poolclass"] = poolclass

    engine = create_async_engine(database_url, **kwargs)
    session_factory = async_sessionmaker(
        bind=engine,
        expire_on_commit=False,
    )
    return engine, session_factory


async def init_db(engine: AsyncEngine) -> None:
    """Create database tables and dialect-specific extensions/indexes.

    Runs create_all for Base models. On PostgreSQL, enables pgvector,
    configures tsv as a generated column, and creates GIN and HNSW indexes.
    On SQLite (unit tests), Postgres-only objects are safely skipped.
    """
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)

        if conn.dialect.name == "postgresql":
            # 1. Enable pgvector extension
            await conn.execute(text("CREATE EXTENSION IF NOT EXISTS vector;"))

            # 2. Configure tsv as a generated tsvector column
            await conn.execute(
                text("""
                DO $$
                BEGIN
                    IF NOT EXISTS (
                        SELECT 1 FROM information_schema.columns
                        WHERE table_name = 'code_chunks'
                          AND column_name = 'tsv'
                          AND is_generated = 'ALWAYS'
                    ) THEN
                        ALTER TABLE code_chunks DROP COLUMN IF EXISTS tsv;
                        ALTER TABLE code_chunks ADD COLUMN tsv tsvector
                            GENERATED ALWAYS AS (to_tsvector('simple', content)) STORED;
                    END IF;
                END $$;
            """)
            )

            # 3. Create GIN index for full-text search
            await conn.execute(
                text(
                    "CREATE INDEX IF NOT EXISTS ix_code_chunks_tsv ON code_chunks USING gin (tsv);"
                )
            )

            # 4. Create HNSW index for vector cosine similarity search
            await conn.execute(
                text(
                    "CREATE INDEX IF NOT EXISTS ix_code_chunks_embedding ON code_chunks USING hnsw (embedding vector_cosine_ops);"
                )
            )


async def get_db(request: Request) -> AsyncGenerator[AsyncSession, None]:
    """FastAPI dependency to yield an active AsyncSession from app state."""
    session_factory: async_sessionmaker[AsyncSession] = (
        request.app.state.sessionmaker
    )
    async with session_factory() as session:
        yield session
