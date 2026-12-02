from sqlalchemy import (
    BigInteger, Text, SmallInteger,
    DateTime, ForeignKey, UniqueConstraint,
    CheckConstraint, func, Identity
)
from sqlalchemy.orm import  relationship
from typing import Optional

from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column




class Base(DeclarativeBase):
    pass

class FeedbackModel(Base):
    __tablename__ = "feedback"

    id: Mapped[int] = mapped_column(
        BigInteger, Identity(always=True), primary_key=True
    )

    message_id: Mapped[int] = mapped_column(
        BigInteger,
        ForeignKey("messages.id", ondelete="CASCADE"),
        nullable=False
    )

    tenant_id: Mapped[str] = mapped_column(Text, nullable=False)
    user_id: Mapped[str] = mapped_column(Text, nullable=False)

    rating: Mapped[int] = mapped_column(
        SmallInteger, nullable=False
    )

    comment: Mapped[Optional[str]] = mapped_column(
        Text, nullable=True
    )

    created_at: Mapped[DateTime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
        nullable=False
    )

    message: Mapped["MessageModel"] = relationship(
        back_populates="feedback"
    )

    __table_args__ = (
        CheckConstraint(
            "rating IN (-1, 1)",
            name="check_feedback_rating"
        ),
        UniqueConstraint(
            "message_id", "user_id",
            name="uq_feedback_message_user"
        ),
    )