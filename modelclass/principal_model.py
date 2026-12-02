from __future__ import annotations
from dataclasses import dataclass, field
from pydantic import BaseModel, Field


class QueryRequest(BaseModel):
    content: str = Field(min_length=1, max_length=20_000)   # real limit enforced by guardrail (returns safe refusal)
    client_message_id: str | None = None


@dataclass
class Principal:
    """Build this from your existing JWT dependency."""
    user_id: str
    tenant_id: str
    role: str
    request_id: str
    groups: list[str] = field(default_factory=list)

    @property
    def acl_principals(self) -> list[str]:
        return ["public", f"user:{self.user_id}", *[f"group:{g}" for g in self.groups]]


class ChatNotFound(Exception): ...
class QuotaExceeded(Exception): ...
