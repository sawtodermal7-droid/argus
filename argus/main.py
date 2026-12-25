"""FastAPI application factory and lifecycle management."""

import logging
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from typing import Any, Optional
from arq import create_pool
from arq.connections import RedisSettings
from fastapi import FastAPI
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession, async_sessionmaker

from argus.api.routes import router as api_router
from argus.config import Settings, get_settings
from argus.db.session import create_engine_and_sessionmaker, init_db

logger = logging.getLogger(__name__)


def create_app(
    settings: Optional[Settings] = None,
    queue: Any = None,
    engine: Optional[AsyncEngine] = None,
    sessionmaker: Optional[async_sessionmaker[AsyncSession]] = None,
) -> FastAPI:
    """Application factory for Argus API.

    Allows injecting settings, database engine/sessionmaker, and background queue
    to keep unit tests isolated, fast, and independent of external Docker services.
    """
    app_settings = settings or get_settings()

    logging.basicConfig(
        level=getattr(logging, app_settings.log_level.upper(), logging.INFO),
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
        nonlocal engine, sessionmaker, queue

        # 1. Setup Database
        if engine is None:
            engine, sessionmaker = create_engine_and_sessionmaker(
                app_settings.database_url
            )

        app.state.engine = engine
        app.state.sessionmaker = sessionmaker
        app.state.settings = app_settings

        # Initialize schema tables (create_all)
        await init_db(engine)
        logger.info("Database schema initialized")

        # 2. Setup Redis Queue if not injected
        if queue is None and app_settings.redis_url:
            try:
                redis_settings = RedisSettings.from_dsn(app_settings.redis_url)
                queue = await create_pool(redis_settings)
                logger.info("Connected to Redis arq queue at %s", app_settings.redis_url)
            except Exception as exc:
                logger.warning(
                    "Could not connect to Redis (%s). Queueing will fail until Redis is available.",
                    exc,
                )
                queue = None

        app.state.queue = queue

        yield

        # Teardown
        if queue is not None and hasattr(queue, "close"):
            await queue.close()
            logger.info("Redis queue connection closed")
        if engine is not None:
            await engine.dispose()
            logger.info("Database engine disposed")

    app = FastAPI(
        title="Argus",
        description="AI Code Review Agent for GitHub Pull Requests",
        version="0.1.0",
        lifespan=lifespan,
    )

    # Initial state assignments
    app.state.settings = app_settings
    app.state.engine = engine
    app.state.sessionmaker = sessionmaker
    app.state.queue = queue

    # Include API routes
    app.include_router(api_router)

    return app


# Default ASGI app instance for uvicorn
app = create_app()
