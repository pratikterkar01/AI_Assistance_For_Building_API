import uuid
from sqlalchemy.ext.asyncio.session import AsyncSession
from sqlalchemy import select,func
from sqlalchemy.exc import SQLAlchemyError
from datetime import datetime, timedelta, timezone
from modelclass import ChatResponse,ChatModel,ChatListResponse,MessageModel,ChatDetailResponse,MessageResponse
from utils import get_settings,get_logger
from fastapi import HTTPException, status
from typing import Optional

global_variables = get_settings()
logger = get_logger(__name__)


def _ids(principal) -> tuple[int, int]:
    """Convert tenant_id / user_id to int, 401 if the token data is bad."""
    try:
        return int(principal.tenant_id), int(principal.user_id)
    except (AttributeError, TypeError, ValueError):
        logger.error("Invalid principal data: %r", principal, exc_info=True)
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "Invalid auth context")

class ChatService:

        # ---------- helper ----------
    async def _get_owned_chat(self, chat_id: int, db: AsyncSession, principal) -> ChatModel:
        tenant_id, user_id = _ids(principal)
        logger.info("Fetching chat id=%s tenant=%s user=%s", chat_id, tenant_id, user_id)
        try:
            stmt = select(ChatModel).where(
                ChatModel.id == chat_id,
                ChatModel.tenant_id == tenant_id,
                ChatModel.user_id == user_id,
                ChatModel.deleted_at.is_(None),
            )

            result = await db.execute(stmt)
            chat = result.scalars().first()

        except SQLAlchemyError:
            logger.exception("DB error while fetching chat id=%s", chat_id)
            raise HTTPException(status.HTTP_500_INTERNAL_SERVER_ERROR, "Database error")

        if chat is None:
            logger.warning("Chat not found id=%s tenant=%s user=%s", chat_id, tenant_id, user_id)
            raise HTTPException(status.HTTP_404_NOT_FOUND, "Chat not found")

        logger.info("Chat found id=%s", chat.id)
        return chat

    # ---------- POST /chats ----------
    async def create_new_chat(self, payload: ChatResponse, db: AsyncSession, principal):
        logger.info("create_new_chat started")
        tenant_id, user_id = _ids(principal)

        try:
            now = datetime.now(timezone.utc)
            window_start = now - timedelta(seconds=global_variables.ACCESS_TOKEN_EXPIRE_MINUTES*60)
            logger.debug("Rate limit window start=%s", window_start)

            # ---- rate limit ----
            recent_count = await db.scalar(
                select(func.count())
                .select_from(ChatModel)
                .where(
                    ChatModel.tenant_id == tenant_id,
                    ChatModel.user_id == user_id,
                    ChatModel.created_at >= window_start,
                )
            ) or 0
            logger.info("Recent chats count=%s limit=%s user=%s",
                        recent_count, global_variables.RATE_LIMIT_MAX_CHATS, user_id)

            if recent_count >= global_variables.RATE_LIMIT_MAX_CHATS:
                logger.warning("Rate limit exceeded tenant=%s user=%s", tenant_id, user_id)
                raise HTTPException(
                    status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                    detail="Too many chats created. Please try again later.",
                    headers={"Retry-After": str(global_variables.ACCESS_TOKEN_EXPIRE_MINUTES*60)},
                )

            # ---- build chat ----
            title = (payload.title or "").strip() or str(uuid.uuid4())
            logger.debug("Using title=%s", title)

            chat = ChatModel(
                tenant_id=tenant_id,
                user_id=user_id,
                title=title,
                created_at=now,
                updated_at=now,
                deleted_at=None,
            )

            # ---- save ----
            db.add(chat)
            await db.commit()
            await db.refresh(chat)
            logger.info("Chat created id=%s tenant=%s user=%s", chat.id, tenant_id, user_id)

            return ChatResponse(id=chat.id, title=chat.title)

        except HTTPException:
            raise  # 429 etc. already logged, pass through
        except SQLAlchemyError:
            await db.rollback()
            logger.exception("DB error while creating chat user=%s", user_id)
            raise HTTPException(status.HTTP_500_INTERNAL_SERVER_ERROR, "Database error")
        except Exception:
            await db.rollback()
            logger.exception("Unexpected error while creating chat user=%s", user_id)
            raise HTTPException(status.HTTP_500_INTERNAL_SERVER_ERROR, "Internal server error")

    # ---------- GET /chats ----------
    async def list_chats(self, db: AsyncSession, principal,
                         cursor: Optional[int], search: Optional[str], limit: int):
        logger.info("list_chats started cursor=%s search=%r limit=%s", cursor, search, limit)
        tenant_id, user_id = _ids(principal)

        try:
            query = select(ChatModel).where(
                ChatModel.tenant_id == tenant_id,
                ChatModel.user_id == user_id,
                ChatModel.deleted_at.is_(None),
            )

            if search and search.strip():
                logger.debug("Applying search filter=%r", search.strip())
                query = query.where(ChatModel.title.ilike(f"%{search.strip()}%"))

            if cursor is not None:
                logger.debug("Applying cursor id < %s", cursor)
                query = query.where(ChatModel.id < cursor)

            query = query.order_by(ChatModel.id.desc()).limit(limit + 1)

            rows = (await db.scalars(query)).all()
            logger.info("Rows fetched=%s", len(rows))

            next_cursor = None
            if len(rows) > limit:
                rows = rows[:limit]
                next_cursor = rows[-1].id
                logger.debug("More pages available next_cursor=%s", next_cursor)

            return ChatListResponse(
                items=[ChatResponse.model_validate(r) for r in rows],
                next_cursor=next_cursor,
            )

        except SQLAlchemyError:
            logger.exception("DB error while listing chats user=%s", user_id)
            raise HTTPException(status.HTTP_500_INTERNAL_SERVER_ERROR, "Database error")
        except Exception:
            logger.exception("Unexpected error while listing chats user=%s", user_id)
            raise HTTPException(status.HTTP_500_INTERNAL_SERVER_ERROR, "Internal server error")

    # ---------- GET /chats/{id} ----------
    async def get_chat(self, chat_id: int, db: AsyncSession, principal):
        logger.info("get_chat started id=%s", chat_id)

        try:
            chat = await self._get_owned_chat(chat_id, db, principal)

            messages = (await db.scalars(
                select(MessageModel)
                .where(MessageModel.chat_id == chat.id)
                .order_by(MessageModel.created_at.asc(), MessageModel.id.asc())
            )).all()
            logger.info("Loaded %s messages for chat id=%s", len(messages), chat.id)

            if messages is None or len(messages) == 0:
                logger.warning("Messages not found id=%s", chat_id)
                raise HTTPException(status.HTTP_404_NOT_FOUND, "Chat not found")

            return ChatDetailResponse(
                id=chat.id,
                title=chat.title,
                created_at=chat.created_at,
                updated_at=chat.updated_at,
                messages=[MessageResponse.model_validate(m) for m in messages],
            )

        except HTTPException:
            raise
        except SQLAlchemyError:
            logger.exception("DB error while loading chat id=%s", chat_id)
            raise HTTPException(status.HTTP_500_INTERNAL_SERVER_ERROR, "Database error")
        except Exception:
            logger.exception("Unexpected error while loading chat id=%s", chat_id)
            raise HTTPException(status.HTTP_500_INTERNAL_SERVER_ERROR, "Internal server error")

    # ---------- PATCH /chats/{id} ----------
    async def rename_chat(self, chat_id: int, payload: ChatResponse,
                          db: AsyncSession, principal):
        logger.info("rename_chat started id=%s new_title=%r", chat_id, payload.title)

        try:
            chat = await self._get_owned_chat(chat_id, db, principal)

            old_title = chat.title
            chat.title = payload.title
            chat.updated_at = datetime.now(timezone.utc)

            await db.commit()
            await db.refresh(chat)
            logger.info("Chat renamed id=%s old=%r new=%r", chat.id, old_title, chat.title)

            return ChatResponse.model_validate(chat)

        except HTTPException:
            raise
        except SQLAlchemyError:
            await db.rollback()
            logger.exception("DB error while renaming chat id=%s", chat_id)
            raise HTTPException(status.HTTP_500_INTERNAL_SERVER_ERROR, "Database error")
        except Exception:
            await db.rollback()
            logger.exception("Unexpected error while renaming chat id=%s", chat_id)
            raise HTTPException(status.HTTP_500_INTERNAL_SERVER_ERROR, "Internal server error")

    # ---------- DELETE /chats/{id} ----------
    async def delete_chat(self, chat_id: int, db: AsyncSession, principal) -> None:
        logger.info("delete_chat started id=%s", chat_id)

        try:
            chat = await self._get_owned_chat(chat_id, db, principal)

            chat.deleted_at = datetime.now(timezone.utc)
            await db.commit()
            logger.info("Chat soft-deleted id=%s", chat_id)

        except HTTPException:
            raise
        except SQLAlchemyError:
            await db.rollback()
            logger.exception("DB error while deleting chat id=%s", chat_id)
            raise HTTPException(status.HTTP_500_INTERNAL_SERVER_ERROR, "Database error")
        except Exception:
            await db.rollback()
            logger.exception("Unexpected error while deleting chat id=%s", chat_id)
            raise HTTPException(status.HTTP_500_INTERNAL_SERVER_ERROR, "Internal server error")

