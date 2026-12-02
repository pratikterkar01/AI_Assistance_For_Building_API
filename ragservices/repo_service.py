"""Persistence. SQLAlchemy async impl against schema.sql; replace with your own models if you already have them."""
from __future__ import annotations
import json
from typing import Protocol
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker


class Repo(Protocol):
    async def get_history(self, chat_id: str, tenant_id: str, user_id: str, turns: int = 3) -> list[dict] | None: ...
    async def get_usage_today(self, tenant_id: str) -> tuple[int, int]: ...   # (queries, tokens)
    async def save_exchange(self, **kw) -> None: ...


class SqlRepo:
    def __init__(self, sm: async_sessionmaker[AsyncSession]):
        self.sm = sm

    async def get_history(self, chat_id, tenant_id, user_id, turns=3):
        """None => chat doesn't exist or isn't owned by this user/tenant (-> 404)."""
        async with self.sm() as s:
            owner = (await s.execute(text("SELECT 1 FROM chats WHERE id=:c AND tenant_id=:t AND user_id=:u"),
                                     dict(c=chat_id, t=tenant_id, u=user_id))).first()
            if not owner:
                return None
            rows = (await s.execute(text(
                "SELECT role, content FROM messages WHERE chat_id=:c AND tenant_id=:t "
                "ORDER BY created_at DESC LIMIT :n"), dict(c=chat_id, t=tenant_id, n=turns * 2))).all()
        return [{"role": r.role, "content": r.content} for r in reversed(rows)]

    async def get_usage_today(self, tenant_id):
        async with self.sm() as s:
            row = (await s.execute(text(
                "SELECT queries, input_tokens + output_tokens AS tok FROM usage_daily "
                "WHERE tenant_id=:t AND day=current_date"), dict(t=tenant_id))).first()
        return (int(row.queries), int(row.tok)) if row else (0, 0)

    async def save_exchange(self, *, chat_id, tenant_id, user_id, message_id, question, answer, citations,
                            input_tokens, output_tokens, cost_usd, latency_ms, cache_hit, degraded,
                            flagged, status, prompt_version, model, trace):
        async with self.sm() as s, s.begin():
            await s.execute(text(
                "INSERT INTO messages (id, chat_id, tenant_id, user_id, role, content, created_at) "
                "VALUES (gen_random_uuid(), :c, :t, :u, 'user', :q, now())"),
                dict(c=chat_id, t=tenant_id, u=user_id, q=question))
            await s.execute(text(
                "INSERT INTO messages (id, chat_id, tenant_id, user_id, role, content, citations, input_tokens, "
                "output_tokens, cost_usd, latency_ms, cache_hit, degraded, flagged, status, prompt_version, model, "
                "trace, created_at) VALUES (:id, :c, :t, :u, 'assistant', :a, CAST(:cit AS jsonb), :it, :ot, :cost, "
                ":lat, :ch, :dg, :fl, :st, :pv, :m, CAST(:tr AS jsonb), now())"),
                dict(id=message_id, c=chat_id, t=tenant_id, u=user_id, a=answer, cit=json.dumps(citations),
                     it=input_tokens, ot=output_tokens, cost=cost_usd, lat=latency_ms, ch=cache_hit, dg=degraded,
                     fl=flagged, st=status, pv=prompt_version, m=model, tr=json.dumps(trace)))
            await s.execute(text(
                "INSERT INTO usage_daily (tenant_id, day, queries, input_tokens, output_tokens, cost_usd, cache_hits) "
                "VALUES (:t, current_date, 1, :it, :ot, :cost, :ch) "
                "ON CONFLICT (tenant_id, day) DO UPDATE SET queries=usage_daily.queries+1, "
                "input_tokens=usage_daily.input_tokens+:it, output_tokens=usage_daily.output_tokens+:ot, "
                "cost_usd=usage_daily.cost_usd+:cost, cache_hits=usage_daily.cache_hits+:ch"),
                dict(t=tenant_id, it=input_tokens, ot=output_tokens, cost=cost_usd, ch=int(cache_hit)))
