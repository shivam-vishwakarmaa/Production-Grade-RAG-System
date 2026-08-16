import asyncpg
from pgvector.asyncpg import register_vector
from app.config import settings

async def get_db_pool():
    pool = await asyncpg.create_pool(settings.database_url)
    # Register pgvector extension
    async with pool.acquire() as conn:
        await register_vector(conn)
    
    # Also register for all future connections in the pool
    async def init_connection(conn):
        await register_vector(conn)
        
    # Re-create pool with initialization
    await pool.close()
    return await asyncpg.create_pool(settings.database_url, init=init_connection)
