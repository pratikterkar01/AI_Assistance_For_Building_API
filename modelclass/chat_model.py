from sqlalchemy import (
    BigInteger, Text, DateTime, ForeignKey,
    func, Identity
)
from sqlalchemy.orm import Mapped, mapped_column, relationship, DeclarativeBase
from typing import Optional,List
from utils.db_client import Base
from pydantic import BaseModel,ConfigDict
from modelclass.message_model import MessageResponse
from datetime import  datetime
class ChatModel(Base):
    __tablename__ = "chats"

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True)
    tenant_id: Mapped[int] = mapped_column(BigInteger, nullable=False)
    user_id: Mapped[int] = mapped_column(BigInteger, nullable=False)
    title: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    created_at: Mapped[DateTime] = mapped_column(DateTime(timezone=True), server_default=func.now(),nullable=False)
    updated_at: Mapped[DateTime] = mapped_column(DateTime(timezone=True),server_default=func.now(),onupdate=func.now(),nullable=False)
    deleted_at: Mapped[Optional[DateTime]] = mapped_column(DateTime(timezone=True),nullable=True)
    # Relationship with messages
    #messages: Mapped[List["MessageModel"]] = relationship( back_populates="chat",cascade="all, delete-orphan" )

class ChatResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)  # Pydantic v2

    id: Optional[int] = None
    title: Optional[str] = None

class ChatListResponse(BaseModel):
    items: List[ChatResponse]
    next_cursor: Optional[int] = None

class ChatDetailResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    title: str
    created_at: datetime
    updated_at: datetime
    messages: List[MessageResponse]
