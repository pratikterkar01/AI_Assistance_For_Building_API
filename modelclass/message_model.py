from sqlalchemy import (
    BigInteger, Text, Integer, Numeric,
    DateTime, ForeignKey, Index, func, Identity,Boolean,String
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column, relationship
from typing import Optional
from utils.db_client import Base
from datetime import datetime
from pydantic import BaseModel,ConfigDict

class MessageModel(Base):
    __tablename__ = "messages"

    id: Mapped[int] = mapped_column(BigInteger, Identity(always=True), primary_key=True)
    chat_id: Mapped[int] = mapped_column(BigInteger,ForeignKey("chats.id", ondelete="CASCADE"),nullable=False    )
    role: Mapped[str] = mapped_column(Text, nullable=False)
    content: Mapped[str] = mapped_column(Text, nullable=False)
    citations: Mapped[Optional[list[dict]]] = mapped_column(JSONB, nullable=True)
    input_tokens: Mapped[Optional[int]] = mapped_column( Integer, default=0  )
    output_tokens: Mapped[Optional[int]] = mapped_column( Integer, default=0 )
    cost_usd: Mapped[Optional[float]] = mapped_column(  Numeric(12, 6), default=0    )
    latency_ms: Mapped[Optional[int]] = mapped_column(Integer)
    #trace_id: Mapped[Optional[str]] = mapped_column(Text)
    cache_hit: Mapped[bool | None] = mapped_column(Boolean)
    degraded: Mapped[bool | None] = mapped_column(Boolean)
    flagged: Mapped[bool | None] = mapped_column(Boolean)
    status: Mapped[str | None] = mapped_column(String)  # ok | output_blocked | client_disconnected | error
    prompt_version: Mapped[str | None] = mapped_column(String)
    model: Mapped[str | None] = mapped_column(String)
    trace: Mapped[dict | None] = mapped_column(JSONB)  # includes langsmith_run_id
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now(), nullable=False)
    # Relationship with chat
    #chat: Mapped["ChatModel"] = relationship(
    #    back_populates="messages"
    #)

    # Relationship with feedback
    feedback: Mapped[list["FeedbackModel"]] = relationship(
        back_populates="message",
        cascade="all, delete-orphan"
    )

    __table_args__ = (
        Index("messages_chat_idx", "chat_id", "created_at"),
    )

class MessageResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    content: Optional[str] = None
    role: Optional[str] = None
    citations: Optional[list[dict]] = None
    input_tokens: Optional[int] = None
    output_tokens: Optional[int] = None
    cost_usd: Optional[float] = None
    latency_ms: Optional[float] = None
