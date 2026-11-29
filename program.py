import uvicorn
from app import app
from Utils.logger import get_logger
from Utils.Config import get_settings
from fastapi import FastAPI
from Controller.chat_controller import router as chat_router
from Controller.document_controller import router as doc_router
from Controller.login_controller import router as login_router
from  Controller.retrival_controller import router as retrival_router
from  Controller.rag_controller import router as rag_router
from Controller.health_controller import router as health_router
from Utils.db_client import check_db_connection,init_db,close_db
import redis.asyncio as aioredis
from app import app
logger = get_logger(__name__)
settings = get_settings()


# Register at import time (not inside startup) so OpenAPI/docs always include every route.
@app.on_event("startup")
async def on_startup():
    logger.info("Starting up AiBuildingAssistanceApi...")
    #init_chromadb()                  # initialise ChromaDB collection
    print("AUTH ENV =", settings.ENV)
    ## Init_sql_db
    if not await check_db_connection():
        raise RuntimeError("Cannot connect to PostgreSQL. Check your .env settings.")
    await init_db()
    app.state.redis = aioredis.from_url(  # NEW (rate limits, MFA)
        settings.REDIS_URL, decode_responses=True, max_connections=100)
    await app.state.redis.ping()
    register_all_routers(app)        # mount all controllers
    logger.info("All routers registered. App ready.")

@app.on_event("shutdown")
async def on_shutdown():
    logger.info("Shutting down gracefully...")
    await close_db()

def register_all_routers(app: FastAPI):
    #app.include_router(health_router, prefix="/api/v1", tags=["Health"])
    app.include_router(health_router, prefix="/api/health_controller", tags=["Health"])
    app.include_router(chat_router, prefix="/api/chat_controller", tags=["Chat"])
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