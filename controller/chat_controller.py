"""POST /chats/{chat_id}/messages  (SSE). Auth / JWT / rate-limit / request-id stay in YOUR gateway + dependency."""
from __future__ import annotations
import json
from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import JSONResponse, StreamingResponse
from middleware.auth_context import get_auth_context
from middleware.auth_context import AuthContext
from ragservices.query_service import QueryService
from modelclass import ChatNotFound, Principal, QueryRequest, QuotaExceeded
from utils import get_logger,get_principal

router = APIRouter()

log= get_logger(__name__)
# ---- ADAPT THESE TWO to your existing code --------------------------------------------------


def get_orchestrator(request: Request) -> QueryService:
    return request.app.state.orchestrator
# ---------------------------------------------------------------------------------------------


def _sse(ev: dict) -> bytes:
    return f"event: {ev['type']}\ndata: {json.dumps(ev, ensure_ascii=False)}\n\n".encode()


@router.post("/chats/{chat_id}/messages")
async def post_message(chat_id: str, body: QueryRequest, request: Request,
                       p: Principal = Depends(get_principal),
                       orch: QueryService = Depends(get_orchestrator)):
    log.info("principal user=%s tenant=%s role=%s chat=%s", p.user_id, p.tenant_id, p.role, chat_id)

    gen = orch.run(body, p, chat_id)
    try:
        first = await gen.__anext__()                    # raises ChatNotFound / QuotaExceeded, else "blocked" or "start"
    except ChatNotFound:
        raise HTTPException(404, "Chat not found")
    except QuotaExceeded:
        return JSONResponse({"error": "quota_exceeded", "message": "Daily usage quota reached."}, status_code=429)
    if first["type"] == "blocked":
        return JSONResponse({"error": "request_blocked", "message": first["message"]}, status_code=400)

    async def stream():
        yield _sse(first)
        try:
            async for ev in gen:
                if await request.is_disconnected():
                    await gen.aclose()                   # QueryService saves the partial answer
                    return
                yield _sse(ev)
            yield b"data: [DONE]\n\n"
        finally:
            await gen.aclose()

    return StreamingResponse(stream(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no",
                                      "X-Request-ID": p.request_id})