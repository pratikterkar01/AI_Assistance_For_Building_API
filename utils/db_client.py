from sqlalchemy import text
from sqlalchemy.ext.asyncio import (
    create_async_engine,
    async_sessionmaker,
    AsyncSession,
)
from sqlalchemy.orm import DeclarativeBase
import importlib, pkgutil
from utils.config import get_settings
from utils.logger import get_logger
from qdrant_client import  models, QdrantClient
import os
logger = get_logger(__name__)
settings = get_settings()

engine = create_async_engine(
    settings.DATABASE_URL,
    echo=settings.DEBUG,      # logs SQL in debug mode
    pool_size=10,
    max_overflow=20,
    pool_pre_ping=True,       # drops dead connections automatically
)
AsyncSessionLocal = async_sessionmaker(
    engine,
    class_=AsyncSession,
    expire_on_commit=False,
    echo=False,
)


class Base(DeclarativeBase):
    pass


async def get_db():
    """FastAPI dependency: one session per request."""
    async with AsyncSessionLocal() as session:
        try:
            yield session
        except Exception:
            await session.rollback()
            raise


async def check_db_connection() -> bool:
    try:
        async with engine.connect() as conn:
            await conn.execute(text("SELECT 1"))
        logger.info("PostgreSQL connection OK")
        return True
    except Exception as e:
        logger.error(f"PostgreSQL connection failed: {e}")
        return False


async def init_db():
    import modelclass
    for m in pkgutil.iter_modules(modelclass.__path__):
        importlib.import_module(f"modelclass.{m.name}")   # registers every model file
    logger.info(f"Tables registered: {sorted(Base.metadata.tables.keys())}")

    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)

def make_client(vector_size: int | None = None) -> QdrantClient:
    if settings.QDRANT_URL:  # server mode (prod)
        client = QdrantClient(url=settings.QDRANT_URL, api_key=settings.qdrant_api_key or None)
        where = settings.QDRANT_URL
    elif settings.ENV == "prod":
        raise RuntimeError("Prod needs RAG_QDRANT_URL; embedded mode allows only one process.")
    else:  # local folder (dev)
        where = settings.DB_ROOT
        if not os.path.isdir(where):
            raise RuntimeError(f"Qdrant folder not found: {where}")
        client = QdrantClient(path=where)

    try:
        names = [c.name for c in client.get_collections().collections]
    except Exception as e:
        raise RuntimeError(f"Could not open Qdrant at {where}: {e}. Local mode allows ONE process; "
                           f"close notebooks or scripts using this folder.") from e

    if settings.QDRANT_COLLECTION not in names:
        size = vector_size or settings.embed_dim
        if not size:
            raise RuntimeError(
                f"Collection '{settings.QDRANT_COLLECTION}' not in {names} and no vector size "
                "given to create it (pass vector_size or set Settings.EMBEDDING_DIM).")
        logger.info("Collection '%s' not found, creating it (size=%s, cosine)",
                    settings.QDRANT_COLLECTION, size)
        try:
            client.create_collection(
                collection_name=settings.QDRANT_COLLECTION,
                vectors_config={"dense": models.VectorParams(size=384, distance=models.Distance.COSINE)},
                # 384 = bge-small
                sparse_vectors_config={"bm25": models.SparseVectorParams(modifier=models.Modifier.IDF)},
            )
        except Exception:
            if not client.collection_exists(settings.QDRANT_COLLECTION):
                raise
        names = [c.name for c in client.get_collections().collections]

    logger.info("Qdrant ready at %s; collections: %s", where, names)
    return client



async def close_db():
    await engine.dispose()