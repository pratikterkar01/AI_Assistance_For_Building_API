"""POST /chats/{chat_id}/messages  (SSE). Auth / JWT / rate-limit / request-id stay in YOUR gateway + dependency."""
from __future__ import annotations
import json
from fastapi import APIRouter, Depends, HTTPException, Request,status,Query,Response
from fastapi.responses import JSONResponse, StreamingResponse
from middleware.auth_context import get_auth_context
from middleware.auth_context import AuthContext
from ragservices.query_service import QueryService
from ragservices.chat_service import ChatService,ChatDetailResponse
from modelclass import ChatNotFound, Principal, QueryRequest, QuotaExceeded,ChatResponse,ChatListResponse,ChatModel
from utils import get_logger,get_principal
from sqlalchemy.ext.asyncio import AsyncSession
from utils.db_client import get_db
from typing import Optional,List

router = APIRouter()

logger= get_logger(__name__)
# ---- ADAPT THESE TWO to your existing code --------------------------------------------------

chat_service = ChatService()
def get_orchestrator(request: Request) -> QueryService:
    return request.app.state.orchestrator
# ---------------------------------------------------------------------------------------------


def _sse(ev: dict) -> bytes:
    return f"event: {ev['type']}\ndata: {json.dumps(ev, ensure_ascii=False)}\n\n".encode()


@router.post("/chats/{chat_id}/messages")
async def post_message(chat_id: str, body: QueryRequest, request: Request,
                       p: Principal = Depends(get_principal),
                       orch: QueryService = Depends(get_orchestrator)):
    logger.info("principal user=%s tenant=%s role=%s chat=%s", p.user_id, p.tenant_id, p.role, chat_id)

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

@router.post("/create_new_chats", response_model=ChatResponse, response_model_exclude_none=True, status_code=201)
async def create_new_chats(payload: ChatResponse,db: AsyncSession = Depends(get_db),principal:Principal = Depends(get_auth_context)):
    result = await chat_service.create_new_chat(payload,db,principal)
    return result
@router.get("/chats", response_model=ChatListResponse)
async def list_chats(cursor: Optional[int] = Query(None),
                     search: Optional[str] = Query(None, max_length=100),
                     limit: int = Query(20, ge=1, le=100),
                     db: AsyncSession = Depends(get_db),
                     principal: Principal = Depends(get_auth_context)):
    logger.info("GET /chats user=%s", principal.user_id)
    return await chat_service.list_chats(db, principal, cursor, search, limit)


@router.get("/get_chats_info/{chat_id}", response_model=ChatDetailResponse)
async def get_chat(chat_id: int,
                   db: AsyncSession = Depends(get_db),
                   principal: Principal = Depends(get_auth_context)):
    logger.info("GET /chats/%s user=%s", chat_id, principal.user_id)
    return await chat_service.get_chat(chat_id, db, principal)


@router.patch("/rename_chats/{chat_id}", response_model=ChatResponse)
async def rename_chat(chat_id: int, payload: ChatResponse,
                      db: AsyncSession = Depends(get_db),
                      principal: Principal = Depends(get_auth_context)):
    logger.info("PATCH /chats/%s user=%s", chat_id, principal.user_id)
    return await chat_service.rename_chat(chat_id, payload, db, principal)


@router.delete("/delete_chats/{chat_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_chat(chat_id: int,
                      db: AsyncSession = Depends(get_db),
                      principal: Principal = Depends(get_auth_context)):
    logger.info("DELETE /chats/%s user=%s", chat_id, principal.user_id)
    await chat_service.delete_chat(chat_id, db, principal)
    return Response(status_code=status.HTTP_204_NO_CONTENT)


