import asyncio

import asyncpg
from pgvector.asyncpg import register_vector

from app.config import settings

_pool: asyncpg.Pool | None = None
_pool_loop: asyncio.AbstractEventLoop | None = None
_pool_lock: asyncio.Lock | None = None
_lock_loop: asyncio.AbstractEventLoop | None = None


def _get_lock() -> asyncio.Lock:
    global _pool_lock, _lock_loop
    loop = asyncio.get_running_loop()
    if _pool_lock is None or _lock_loop is not loop:
        _pool_lock = asyncio.Lock()
        _lock_loop = loop
    return _pool_lock


async def _init_connection(conn: asyncpg.Connection) -> None:
    await register_vector(conn)


async def init_db_pool() -> asyncpg.Pool:
    """Create or return the singleton asyncpg pool with pgvector registered."""
    global _pool, _pool_loop
    loop = asyncio.get_running_loop()

    if _pool is not None and _pool_loop is loop and not getattr(_pool, "_closed", False):
        return _pool

    async with _get_lock():
        if _pool is not None and _pool_loop is loop and not getattr(_pool, "_closed", False):
            return _pool
        if (
            _pool is not None
            and not getattr(_pool, "_closed", False)
            and _pool_loop is not None
            and not _pool_loop.is_closed()
        ):
            await _pool.close()
        _pool = await asyncpg.create_pool(
            settings.database_url,
            min_size=2,
            max_size=10,
            init=_init_connection,
        )
        _pool_loop = loop
        return _pool


async def get_db_pool() -> asyncpg.Pool:
    """Return the shared singleton asyncpg pool."""
    return await init_db_pool()


async def close_db_pool() -> None:
    """Close the singleton connection pool on shutdown."""
    global _pool, _pool_loop
    if _pool is not None and not getattr(_pool, "_closed", False):
        await _pool.close()
    _pool = None
    _pool_loop = None

