"""Call build_orchestrator() inside your FastAPI lifespan and include the router. See README."""
from __future__ import annotations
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
    logger.info("inside the build_orchestrator in wiring service")
    #logger.info("build_orchestrator pid=%s ppid=%s", os.getpid(), os.getppid())
    #logger.info("CALL STACK:\n%s", "".join(traceback.format_stack()))
    # in build_orchestrator:
    if s.cache_enabled:
        redis_bin = Redis.from_url(s.REDIS_URL, decode_responses=False)
        cache = SemanticCache(redis_bin, s)
        await cache.ensure_index()
    else:
        cache = NullCache()
    qdrant_client = db_client.make_client()
    answer_llm, rewrite_llm = build_llms(s)
    if s.use_fakes:
        logger.info(f"use_fake is trues use bypass for the funtionality testing")
        if s.ENV == "prod":
            raise RuntimeError("use_fakes is not allowed in prod")
        from ragservices import fake as fakes
        llm = fakes.fake_llm()
        return QueryService(Deps(
             repo=fakes.FakeRepo(), cache=fakes.NullCache(), embeddings=fakes.FakeEmbeddings(),
            retriever=HybridRetriever(qdrant_client, s), reranker=Reranker(s),
            answer_llm=llm, rewrite_llm=llm, tracing=Tracing(s)))


    logger.info("inside the build_orchestrator just before the QueryService initialization")

    return QueryService(Deps(
         repo=SqlRepo(session_maker), cache=cache, embeddings=build_embeddings(s.EMBEDDING_MODEL,"embedding"),
        retriever=HybridRetriever(qdrant_client, s),
        reranker=Reranker(s), answer_llm=answer_llm, rewrite_llm=rewrite_llm, tracing=Tracing(s)))

