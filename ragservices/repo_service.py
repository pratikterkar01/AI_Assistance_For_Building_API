"""Persistence. SQLAlchemy async impl against schema.sql; replace with your own models if you already have them."""
from __future__ import annotations
import json
from typing import Protocol
from sqlalchemy import text,select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker
from utils import get_logger
from modelclass.chat_model import ChatModel
from datetime import datetime,timezone, timedelta
from decimal import Decimal
log = get_logger(__name__)
class Repo(Protocol):
    async def get_history(self, chat_id: str, tenant_id: str, user_id: str, turns: int = 3) -> list[dict] | None: ...
    async def get_usage_today(self, tenant_id: str) -> tuple[int, int]: ...   # (queries, tokens)
    async def save_exchange(self, **kw) -> None: ...


class SqlRepo:
    def __init__(self, sm: async_sessionmaker[AsyncSession]):
        self.sm = sm

    async def get_history(self, chat_id, tenant_id, user_id, turns=3):
        """None => chat doesn't exist or isn't owned by this user/tenant (-> 404)."""
        log.info("Inside get_history")

        try:
            chat_id, tenant_id, user_id = int(chat_id), int(tenant_id), int(user_id)
            log.info("get_history chat=%s tenant=%s user=%s", chat_id, tenant_id, user_id)

            async with self.sm() as s:
                #owner = (await s.execute(text("SELECT 1 FROM chats WHERE id=:chat_id AND tenant_id=:tenant_id AND user_id=:user_id"),
                 #                        dict(id=chat_id, tenant_id=tenant_id, u=user_id))).first()
                owner = (await s.execute(
                    select(ChatModel.id).where(
                        ChatModel.id == (chat_id),
                        ChatModel.tenant_id == (tenant_id),
                        ChatModel.user_id == user_id,
                    )
                )).first()
                if not owner:
                    return None
                #compiled = owner.compile()
                #log.info("SQL: %s | params: %s", compiled, compiled.params)

                rows = (await s.execute(
                    text(
                        "SELECT role, content FROM messages "
                        "WHERE chat_id = :chat_id "
                        "ORDER BY created_at DESC LIMIT :n"
                    ),
                    dict(chat_id=chat_id, n=turns * 2),
                )).all()
            return [{"role": r.role, "content": r.content} for r in reversed(rows)]
        except (TypeError, ValueError):
            return None


    async def get_usage_today(self, tenant_id):
        async with self.sm() as s:
            row = (await s.execute(text(
                "SELECT queries, input_tokens + output_tokens AS tok FROM usage_daily "
                "WHERE tenant_id=:t AND day=current_date"), dict(t=tenant_id))).first()
        return (int(row.queries), int(row.tok)) if row else (0, 0)

    async def save_exchange(
            self, *, chat_id, tenant_id, user_id, question, answer,
            citations=None, input_tokens=None, output_tokens=None, cost_usd=None,
            latency_ms=None, cache_hit=None, degraded=None, flagged=None,
            status=None, prompt_version=None, model=None, trace=None,
    ) :
        chat_id, tenant_id, user_id = int(chat_id), int(tenant_id), int(user_id)
        cost = Decimal(str(cost_usd)) if cost_usd is not None else None

        now = datetime.now(timezone.utc)
        user_ts = now
        assistant_ts = now + timedelta(milliseconds=1)  # keeps user row before assistant row
        day = now.date()

        async with self.sm() as s, s.begin():
            # 1) user message
            await s.execute(
                text(
                    "INSERT INTO messages (chat_id, tenant_id, user_id, role, content, created_at) "
                    "VALUES (:c, :t, :u, :r, :q, :ts)"
                ),
                dict(c=chat_id, t=tenant_id, u=user_id, r="user", q=question, ts=user_ts),
            )

            # 2) assistant message
            res = await s.execute(
                text(
                    "INSERT INTO messages (chat_id, tenant_id, user_id, role, content, citations, "
                    "input_tokens, output_tokens, cost_usd, latency_ms, cache_hit, degraded, flagged, "
                    "status, prompt_version, model, trace, created_at) "
                    "VALUES (:c, :t, :u, :r, :a, CAST(:cit AS jsonb), :it, :ot, :cost, :lat, :ch, "
                    ":dg, :fl, :st, :pv, :m, CAST(:tr AS jsonb), :ts) "
                    "RETURNING id"
                ),
                dict(
                    c=chat_id, t=tenant_id, u=user_id, r="assistant", a=answer,
                    cit=json.dumps(citations) if citations is not None else None,
                    it=input_tokens, ot=output_tokens, cost=cost, lat=latency_ms,
                    ch=cache_hit, dg=degraded, fl=flagged, st=status,
                    pv=prompt_version, m=model,
                    tr=json.dumps(trace) if trace is not None else None,
                    ts=assistant_ts,
                ),
            )
            assistant_id = res.scalar_one()

            # 3) daily usage
            await s.execute(
                text(
                    "INSERT INTO usage_daily (tenant_id, day, queries, input_tokens, output_tokens, cost_usd, cache_hits) "
                    "VALUES (:t, :day, :qn, :it, :ot, :cost, :ch) "
                    "ON CONFLICT (tenant_id, day) DO UPDATE SET "
                    "queries       = COALESCE(usage_daily.queries, 0) + EXCLUDED.queries, "
                    "input_tokens  = COALESCE(usage_daily.input_tokens, 0)  + EXCLUDED.input_tokens, "
                    "output_tokens = COALESCE(usage_daily.output_tokens, 0) + EXCLUDED.output_tokens, "
                    "cost_usd      = COALESCE(usage_daily.cost_usd, 0)      + EXCLUDED.cost_usd, "
                    "cache_hits    = COALESCE(usage_daily.cache_hits, 0)    + EXCLUDED.cache_hits"
                ),
                dict(
                    t=str(tenant_id),  # usage_daily.tenant_id is text
                    day=day, qn=1,
                    it=input_tokens or 0, ot=output_tokens or 0,
                    cost=cost or Decimal(0), ch=1 if cache_hit else 0,
                ),
            )
