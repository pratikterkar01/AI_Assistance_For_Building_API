from sqlalchemy import (
    BigInteger, Text, Integer, Numeric,
    DateTime, ForeignKey, Index, func, Identity
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column, relationship
from typing import Optional

from sqlalchemy.orm import DeclarativeBase
class Base(DeclarativeBase):
    pass


class MessageModel(Base):
    __tablename__ = "messages"

    id: Mapped[int] = mapped_column(
        BigInteger, Identity(always=True), primary_key=True
    )

    chat_id: Mapped[int] = mapped_column(
        BigInteger,
        ForeignKey("chats.id", ondelete="CASCADE"),
        nullable=False
    )

    role: Mapped[str] = mapped_column(Text, nullable=False)
    content: Mapped[str] = mapped_column(Text, nullable=False)

    citations: Mapped[Optional[dict]] = mapped_column(
        JSONB, nullable=True
    )

    input_tokens: Mapped[Optional[int]] = mapped_column(
        Integer, default=0
    )

    output_tokens: Mapped[Optional[int]] = mapped_column(
        Integer, default=0
    )

    cost_usd: Mapped[Optional[float]] = mapped_column(
        Numeric(12, 6), default=0
    )

    latency_ms: Mapped[Optional[int]] = mapped_column(Integer)

    trace_id: Mapped[Optional[str]] = mapped_column(Text)

    created_at: Mapped[DateTime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
        nullable=False
    )

    # Relationship with chat
    chat: Mapped["ChatModel"] = relationship(
        back_populates="messages"
    )

    # Relationship with feedback
    feedback: Mapped[list["FeedbackModel"]] = relationship(
        back_populates="message",
        cascade="all, delete-orphan"
    )

    __table_args__ = (
        Index("messages_chat_idx", "chat_id", "created_at"),
    )