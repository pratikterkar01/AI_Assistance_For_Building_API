from sqlalchemy import (
    BigInteger, Integer, Text, Date,
    Numeric, UniqueConstraint, Identity
)
from sqlalchemy.orm import Mapped, mapped_column
from sqlalchemy.orm import DeclarativeBase
class Base(DeclarativeBase):
    pass

class UsageDailyModel(Base):
    __tablename__ = "usage_daily"

    id: Mapped[int] = mapped_column(
        BigInteger, Identity(always=True), primary_key=True
    )

    tenant_id: Mapped[str] = mapped_column(Text, nullable=False)

    day: Mapped[Date] = mapped_column(
        Date, nullable=False
    )

    queries: Mapped[int] = mapped_column(
        Integer, default=0, server_default="0"
    )

    input_tokens: Mapped[int] = mapped_column(
        BigInteger, default=0, server_default="0"
    )

    output_tokens: Mapped[int] = mapped_column(
        BigInteger, default=0, server_default="0"
    )

    cost_usd: Mapped[float] = mapped_column(
        Numeric(14, 6), default=0, server_default="0"
    )

    cache_hits: Mapped[int] = mapped_column(
        Integer, default=0, server_default="0"
    )

    __table_args__ = (
        UniqueConstraint(
            "tenant_id", "day",
            name="uq_usage_tenant_day"
        ),
    )