from datetime import datetime

from sqlalchemy import CheckConstraint, Date, Float, ForeignKey, String, Text, UniqueConstraint
from sqlalchemy.orm import Mapped, mapped_column

from src.models.base import Base, new_id, utcnow


class Claim(Base):
    """One bench trial per batch sample; a day holds at most three slots."""

    __tablename__ = "claims"
    __table_args__ = (
        UniqueConstraint("dataset_id", "sample_id", name="one_claim_per_sample"),
        CheckConstraint("slot >= 1 AND slot <= 3", name="claim_slot_in_day"),
        UniqueConstraint("bench_day", "slot", name="one_claim_per_bench_slot"),
        CheckConstraint("measured_kpa IS NULL OR (measured_kpa >= 0.1 AND measured_kpa <= 30)",
                        name="measured_kpa_in_range"),
    )
    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_id)
    dataset_id: Mapped[str] = mapped_column(ForeignKey("datasets.id"), index=True)
    run_id: Mapped[str] = mapped_column(ForeignKey("runs.id"), index=True)
    sample_id: Mapped[str] = mapped_column(String(120))
    claimed_by: Mapped[str] = mapped_column(String(160))
    claimed_at: Mapped[datetime] = mapped_column(default=utcnow)
    bench_day: Mapped[datetime.date] = mapped_column(Date, index=True)
    slot: Mapped[int]
    measured_kpa: Mapped[float | None] = mapped_column(Float, nullable=True)
    measured_by: Mapped[str | None] = mapped_column(String(160), nullable=True)
    measured_at: Mapped[datetime | None] = mapped_column(nullable=True)
    note: Mapped[str | None] = mapped_column(Text, nullable=True)
