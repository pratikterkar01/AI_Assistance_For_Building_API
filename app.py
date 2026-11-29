from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from Utils.logger import get_logger
from Utils.exception  import register_exception_handlers
from uuid import uuid4
from slowapi import Limiter
from slowapi.util import get_remote_address
from slowapi.errors import RateLimitExceeded
from slowapi.middleware import SlowAPIMiddleware
from fastapi.responses import JSONResponse
import os
logger = get_logger(__name__)

def create_app() -> FastAPI:
    app = FastAPI(
        title="AI Smart Building Assistant",
        description="RAG-powered Q&A over ASHRAE and BMS documents",
        version="1.0.0",
        docs_url="/docs",
        redoc_url="/redoc",
    )

    app.add_middleware(
        CORSMiddleware,
        # "*" + credentials is rejected by browsers, so the refresh cookie would never be sent.
        allow_origins=[o.strip() for o in os.getenv("CORS_ORIGINS", "http://localhost:3000").split(",")],
        #allow_origins=["*"],          # tighten in prod
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    register_exception_handlers(app)

    @app.middleware("http")
    async def request_id_mw(request, call_next):
        rid = request.headers.get("x-request-id") or str(uuid4())
        request.state.request_id = rid
        resp = await call_next(request)
        resp.headers["X-Request-ID"] = rid
        return resp
    logger.info("FastAPI app created successfully")
    return app

app = create_app()
limiter = Limiter(key_func=get_remote_address)
app.state.limiter = limiter
app.add_exception_handler(
    RateLimitExceeded,
    lambda request,exc: JSONResponse(
        status_code=429,
        content={
            "headers": {"X-RateLimit-Remaining": "429"},
            "Message": "Rate limit exceeded",
        }
    )
)
app.add_middleware(SlowAPIMiddleware)
