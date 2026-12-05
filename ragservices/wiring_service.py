"""Call build_orchestrator() inside your FastAPI lifespan and include the router. See README."""
from __future__ import annotations
import os
from qdrant_client import  AsyncQdrantClient,models
from redis.asyncio import Redis
from sqlalchemy.ext.asyncio import AsyncSession
from utils import logger,SemanticCache,get_logger,get_settings,db_client
from ragservices.graph_service import Deps
from ragservices.llm_factory import build_embeddings, build_llms
from ragservices.repo_service import SqlRepo
from ragservices.rerank_service import Reranker
from ragservices.graph_retrieval_service import  HybridRetriever
from ragservices.tracing_service import  Tracing
from ragservices.query_service  import QueryService

Settings = get_settings()
logger = get_logger(__name__)

class NullCache:
    async def ensure_index(self): pass
    async def get(self, *a): return None
    async def put(self, *a): pass


async def build_orchestrator(s: Settings, session_maker: AsyncSession) -> QueryService:
    # in build_orchestrator:
    if s.cache_enabled:
        redis_bin = Redis.from_url(s.REDIS_URL, decode_responses=False)
        cache = SemanticCache(redis_bin, s)
        await cache.ensure_index()
    else:
        cache = NullCache()
    qdrant_client = db_client.make_client()
    answer_llm, rewrite_llm = build_llms(s)
    return QueryService(Deps(
         repo=SqlRepo(session_maker), cache=cache, embeddings=build_embeddings(s),
        retriever=HybridRetriever(qdrant_client, s),
        reranker=Reranker(s), answer_llm=answer_llm, rewrite_llm=rewrite_llm, tracing=Tracing(s)))

'''async def make_client() -> AsyncQdrantClient:
    where = None
    if Settings.QDRANT_URL:                                              # server mode (prod)
        client = AsyncQdrantClient(collections=Settings.QDRANT_COLLECTION, url=Settings.QDRANT_URL, api_key=Settings.qdrant_api_key or None)
        where= Settings.QDRANT_URL
    elif Settings.ENV == "prod":
        raise RuntimeError("Prod needs RAG_QDRANT_URL; embedded mode allows only one process.")
    else:                                                       # local folder (dev)
        where =  Settings.DB_ROOT
        if not os.path.isdir(where):
            raise RuntimeError(f"Qdrant folder not found: {where}")
        client = AsyncQdrantClient(path=where)
    try:
        names = [c.name for c in (await client.get_collections()).collections]
    except Exception as e:
        raise RuntimeError(f"Could not open Qdrant at {where}: {e}. Local mode allows ONE process; "
                           f"close notebooks or scripts using this folder.") from e
    if Settings.qdrant_collection not in names:
        raise RuntimeError(f"Collection '{Settings.qdrant_collection}' not in {names}")
    logger.info("Qdrant ready at %s; collections: %s", where, names)    # logger, not print
    return client'''
