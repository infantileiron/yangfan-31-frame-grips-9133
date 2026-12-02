"""Daily bench capacity in Beijing time.

The bench measures three samples per Beijing calendar day.  A claim that has
not been measured yet already occupies one of that day's slots, so a day is
tracked with a counter row that is locked while a claim is created.  At most
three claims can be created per Beijing day; claims are never moved to another
day, and a measured claim keeps its slot.
"""

from datetime import timedelta, timezone

from sqlalchemy import select
from sqlalchemy.exc import IntegrityError

from src.constants.workflow import Stage

# China has no daylight saving, so a fixed offset is exact and needs no tz db.
BEIJING = timezone(timedelta(hours=8), "Asia/Shanghai")
TIMEZONE_LABEL = "Asia/Shanghai"
DAILY_BENCH_SLOTS = 3


def beijing_day(moment):
    return moment.replace(tzinfo=timezone.utc).astimezone(BEIJING).date()


def status(claim):
    return "measured" if claim.measured_kpa is not None else "pending"


def lock_day(db, day):
    """Create the day's counter row if needed and lock it for this transaction."""
    from src.models.bench_day import BenchDay

    dialect = db.get_bind().dialect.name
    if dialect == "postgresql":
        from sqlalchemy.dialects.postgresql import insert

        db.execute(
            insert(BenchDay).values(bench_day=day, booked=0).on_conflict_do_nothing()
        )
    else:
        try:
            with db.begin_nested():
                db.add(BenchDay(bench_day=day, booked=0))
                db.flush()
        except IntegrityError:
            pass
    return db.scalar(select(BenchDay).where(BenchDay.bench_day == day).with_for_update())


def booked(db, day):
    from src.models.bench_day import BenchDay

    counter = db.scalar(select(BenchDay).where(BenchDay.bench_day == day))
    return counter.booked if counter is not None else 0



def claim_on_day(db, sample_id, day):
    from src.models.claim import Claim

    return db.scalar(select(Claim).where(Claim.sample_id == sample_id, Claim.bench_day == day))


def claims_for(db, run_id=None, dataset_id=None):
    from src.models.claim import Claim

    query = select(Claim).order_by(Claim.claimed_at, Claim.id)
    if run_id is not None:
        query = query.where(Claim.run_id == run_id)
    if dataset_id is not None:
        query = query.where(Claim.dataset_id == dataset_id)
    return db.scalars(query).all()


def measurements(claims):
    return [
        {"sample_id": claim.sample_id, "slip_stop_kpa": claim.measured_kpa}
        for claim in claims if claim.measured_kpa is not None
    ]


def latest_succeeded_run(db, dataset_id):
    from src.models.run import Run

    return db.scalar(
        select(Run).where(Run.dataset_id == dataset_id, Run.status == Stage.SUCCEEDED.value)
        .order_by(Run.finished_at.desc(), Run.created_at.desc()).limit(1)
    )
