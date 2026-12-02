from datetime import date

from sqlalchemy import Integer
from sqlalchemy.orm import Mapped, mapped_column

from src.models.base import Base


class BenchDay(Base):
    """Beijing-day counter of bench slots, locked while a claim is created."""

    __tablename__ = "bench_days"
    bench_day: Mapped[date] = mapped_column(primary_key=True)
    booked: Mapped[int] = mapped_column(Integer, default=0)
