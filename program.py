import uvicorn
from utils.logger import get_logger
from utils.config import get_settings
from fastapi import FastAPI,Depends
#from controller.chat_controller import router as chat_router
from controller.document_controller import router as doc_router
from controller.login_controller import router as login_router
from  controller.retrival_controller import router as retrival_router
from  controller.rag_controller import router as rag_router
from controller.health_controller import router as health_router
from utils.db_client import check_db_connection,close_db,get_db
import redis.asyncio as aioredis
from app import app
from middleware.auth_context import get_auth_context
from utils.db_client import get_db


logger = get_logger(__name__)
settings = get_settings()


# Register at import time (not inside startup) so OpenAPI/docs always include every route.
@app.on_event("startup")
async def on_startup():
    logger.info("Starting up AiBuildingAssistanceApi...")
    #init_chromadb()                  # initialise ChromaDB collection
    print("AUTH ENV =", settings.ENV)
    # Fail loudly on weak prod config instead of running insecurely.
    if settings.ENV == "prod":
        if not settings.CAPTCHA_SECRETE:
            raise RuntimeError("CAPTCHA_SECRETE is required in prod")
        if not settings.REQUIRE_EMAIL_VERIFICATION:
            logger.warning("REQUIRE_EMAIL_VERIFICATION ignored in prod (always enforced)")
    get_db()

    ## Init_sql_db
    if not await check_db_connection():
        raise RuntimeError("Cannot connect to PostgreSQL. Check your .env settings.")
    await init_db()
    #app.state.redis = aioredis.from_url(  # NEW (rate limits, MFA)
     #   settings.REDIS_URL, decode_responses=True, max_connections=100)
    #await app.state.redis.ping()

def register_all_routers(app: FastAPI):
    auth = [Depends(get_auth_context)]
    #app.include_router(health_router, prefix="/api/v1", tags=["Health"])
    app.include_router(health_router, prefix="/api/health_controller", tags=["Health"])
    #app.include_router(chat_router, prefix="/api/chat_controller", tags=["Chat"])
    app.include_router(doc_router, prefix="/api/document_controller", tags=["Documents"])
    app.include_router(retrival_router, prefix="/api/retrival_controller", tags=["Retrival"])
    app.include_router(rag_router, prefix="/api/rag_controller", tags=["Rag"])
    app.include_router(login_router, prefix="/api/login_controller", tags=["Login"])
    #app.include_router(eval_router, prefix="/api/v1", tags=["Evaluation"])
register_all_routers(app)
logger.info("All routers registered. App ready.")

@app.on_event("shutdown")
async def on_shutdown():
    logger.info("Shutting down gracefully...")

    orchestrator = getattr(app.state, "orchestrator", None)
    if orchestrator is not None:
        try:
            await orchestrator.aclose()  # closes Qdrant + semantic-cache Redis
        except Exception:
            logger.exception("Error closing orchestrator")

    #redis = getattr(app.state, "redis", None)
    '''if redis is not None:
        try:
            await redis.aclose()
        except Exception:
            logger.exception("Error closing redis")'''

    await close_db()

def register_all_routers(app: FastAPI):
    auth = [Depends(get_auth_context)]
    #app.include_router(health_router, prefix="/api/v1", tags=["Health"])
    app.include_router(health_router, prefix="/api/health_controller", tags=["Health"])
    #app.include_router(chat_router, prefix="/api/chat_controller", tags=["Chat"])
    app.include_router(doc_router, prefix="/api/document_controller", tags=["Documents"])
    app.include_router(retrival_router, prefix="/api/retrival_controller", tags=["Retrival"])
    app.include_router(rag_router, prefix="/api/rag_controller", tags=["Rag"])
    app.include_router(login_router, prefix="/api/login_controller", tags=["Login"])
    #app.include_router(eval_router, prefix="/api/v1", tags=["Evaluation"])
register_all_routers(app)


if __name__ == "__main__":
    uvicorn.run(
        "program:app",
        host=settings.HOST,
        port=settings.PORT,
        reload=settings.DEBUG,
        log_level="info",
    )