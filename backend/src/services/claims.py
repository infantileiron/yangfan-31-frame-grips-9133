from fastapi import HTTPException
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError

from src.business import bench
from src.business.calibration import CLAIMABLE
from src.business.profile import PROFILE
from src.business.algorithm import analyze
from src.business.press_sheet import press_sheet
from src.business.selection import plan_hint, project
from src.constants.workflow import Stage
from src.models.base import utcnow as _now
from src.models.claim import Claim
from src.models.run import Run
from src.services import datasets
from src.services.audit import record


def require_active_run(db, dataset_id=None):
    if dataset_id is not None:
        datasets.require(db, dataset_id)
        run = bench.latest_succeeded_run(db, dataset_id)
        if run is None:
            raise HTTPException(409, "该数据版本还没有成功的计算，先提交一次预压计算。")
        return run
    run = db.scalar(
        select(Run).where(Run.status == Stage.SUCCEEDED.value)
        .order_by(Run.finished_at.desc(), Run.created_at.desc()).limit(1)
    )
    if run is None:
        raise HTTPException(409, "还没有成功的计算，先提交一次预压计算。")
    return run


def projection(db, run):
    dataset = datasets.require(db, run.dataset_id)
    claims = bench.claims_for(db, dataset_id=dataset.id)
    ids = {row["sample_id"] for row in dataset.rows}
    scoped = [claim for claim in claims if claim.sample_id in ids]
    return project(dataset.rows, run.parameter, bench.measurements(scoped)), dataset, claims


def claim_view(claim):
    return {
        "id": claim.id, "run_id": claim.run_id, "dataset_id": claim.dataset_id,
        "sample_id": claim.sample_id, "bench_day": claim.bench_day.isoformat(),
        "slot": claim.slot, "status": bench.status(claim),
        "claimed_by": claim.claimed_by, "claimed_at": iso(claim.claimed_at),
        "measured_kpa": claim.measured_kpa, "measured_by": claim.measured_by,
        "measured_at": iso(claim.measured_at), "note": claim.note,
    }


def iso(moment):
    from src.schemas.resources import utc
    return utc(moment)


def plan_payload(db, run):
    projected, dataset, claims = projection(db, run)
    today = bench.beijing_day(_now())
    used = bench.booked(db, today)
    remaining = max(0, bench.DAILY_BENCH_SLOTS - used)
    options = [{key: value for key, value in option.items() if key != "cohort"}
               for option in projected["options"]]
    decision, basis = _decision(projected, claims, remaining, today)
    recommended = projected["recommended"] if decision == "claim" else None

    decided = ("安排样框预压", "换背衬或扩大垫面")
    ready = [
        row for row in projected["candidates"]
        if projected["assessments"][row["sample_id"]]["decision"] in decided
    ]
    blocking = [
        {
            "sample_id": row["sample_id"], "frame": row["frame"],
            "backing_grade": row["backing_grade"], "decision": assessment["decision"],
            "reason": assessment["reason"], "claimable": True,
            "interval_low_kpa": assessment["low"], "interval_high_kpa": assessment["high"],
            "surface_limit_kpa": row["surface_limit_kpa"],
        }
        for row in projected["candidates"]
        for assessment in [projected["assessments"][row["sample_id"]]]
        if assessment["decision"] in CLAIMABLE
    ]
    return {
        "run_id": run.id, "dataset_id": dataset.id, "dataset_name": dataset.name,
        "parameter": run.parameter,
        "bench": {
            "timezone": bench.TIMEZONE_LABEL, "date": today.isoformat(),
            "daily_slots": bench.DAILY_BENCH_SLOTS, "booked_today": used,
            "remaining_today": remaining,
        },
        "decision": decision, "basis": basis,
        "sample": recommended,
        "options": options,
        "blocking": blocking,
        "ready": [
            {
                "sample_id": row["sample_id"], "frame": row["frame"],
                "decision": project_row["decision"], "reason": project_row["reason"],
            }
            for row in ready
            for project_row in [projected["assessments"][row["sample_id"]]]
        ],
        "calibration": projected["calibration"].summary(),
        "claims": [claim_view(claim) for claim in claims],
        "notes": PROFILE["bench"]["notes"],
    }


def _decision(projected, claims, remaining, today):
    recommended = projected["recommended"]
    by_sample = {claim.sample_id: claim for claim in claims}
    if recommended is None:
        return "stop", projected["stop"]["reason"]
    pending = by_sample.get(recommended["sample_id"])
    if pending is not None and pending.measured_kpa is None:
        return "wait", (
            f"候选 {recommended['sample_id']} 已领未测，占着北京时间 {today} 的台架名额；"
            "等实测入账后再校正估算、选下一片。"
        )
    if remaining <= 0:
        return "wait", (
            f"北京时间 {today} 三个台架名额已满（已领未测也占名额），今天不能再领。"
            f"{projected['stop']['reason']}"
        )
    if projected["stop"]["stop"]:
        return "stop", projected["stop"]["reason"]
    return "claim", projected["stop"]["reason"]


def claim_sample(sample_id, actor, dataset_id=None):
    from src.config.settings import Session

    with Session.begin() as db:
        run = require_active_run(db, dataset_id)
        projected, dataset, claims = projection(db, run)
        if sample_id not in projected["assessments"]:
            raise HTTPException(422, "该试片不属于当前计算单的待压样框。")
        existing = next((claim for claim in claims if claim.sample_id == sample_id), None)
        if existing is not None:
            raise HTTPException(409, {
                "detail": "该样框此前已领过，不能重复领片。",
                "claim": claim_view(existing),
            })
        claimed_today = bench.claim_on_day(db, sample_id, bench.beijing_day(_now()))
        if claimed_today is not None:
            raise HTTPException(409, {
                "detail": "该样框今天已领过，不能重复领片。",
                "claim": claim_view(claimed_today),
            })
        assessment = projected["assessments"][sample_id]
        if assessment["decision"] not in CLAIMABLE:
            raise HTTPException(409, {
                "detail": f"该样框当前分流为「{assessment['decision']}」，不需要再领试片。",
                "reason": assessment["reason"],
            })
        today = bench.beijing_day(_now())
        remaining = max(0, bench.DAILY_BENCH_SLOTS - bench.booked(db, today))
        decision, basis = _decision(projected, claims, remaining, today)
        if decision != "claim":
            raise HTTPException(409, {
                "detail": f"当前不宜领片（{decision}）：{basis}",
                "decision": decision, "basis": basis,
            })
        best = projected["recommended"]["sample_id"]
        if sample_id != best:
            raise HTTPException(409, {
                "detail": (f"应先领预计让最多同批样框判清的 {best}，"
                           f"而不是 {sample_id}；改领会少判清样框。"),
                "recommended": best,
                "basis": projected["stop"]["reason"],
            })
        counter = bench.lock_day(db, today)
        if counter.booked >= bench.DAILY_BENCH_SLOTS:
            raise HTTPException(409, {
                "detail": (f"北京时间 {today} 三个台架名额已满（已领未测也占当天名额），"
                           "今天不能再领。"),
                "bench": {"date": today.isoformat(), "booked_today": counter.booked,
                          "remaining_today": 0},
            })
        counter.booked += 1
        slot = counter.booked
        claim = Claim(
            dataset_id=dataset.id, run_id=run.id, sample_id=sample_id,
            claimed_by=actor, bench_day=today, slot=slot,
        )
        db.add(claim)
        try:
            db.flush()
        except IntegrityError as exc:
            raise HTTPException(409, "该样框已领取，或该名额已被占用，请刷新后重试。") from exc
        record(db, actor, "sample_claimed", claim.id)
        claims.append(claim)
        remaining_today = bench.DAILY_BENCH_SLOTS - slot
        decision, basis = _decision(projected, claims, remaining_today, today)
        response = {
            **claim_view(claim),
            "bench": {"date": today.isoformat(), "daily_slots": bench.DAILY_BENCH_SLOTS,
                      "booked_today": slot, "remaining_today": remaining_today},
            "next": {"decision": decision, "basis": basis,
                     "sample_id": None if decision != "claim" else projected["recommended"]["sample_id"]},
        }
    return response


def measure(claim_id, body, actor):
    from src.config.settings import Session

    with Session.begin() as db:
        claim = db.scalar(select(Claim).where(Claim.id == claim_id).with_for_update())
        if claim is None:
            raise HTTPException(404, "领片记录不存在。")
        if claim.measured_kpa is not None:
            if claim.measured_kpa == body.slip_stop_kpa:
                return {**claim_view(claim), "duplicate_ignored": True}
            raise HTTPException(409, {
                "detail": (f"该试片已回传入账 {claim.measured_kpa:g} kPa，"
                           "重复回传不会重复入账，也不会覆盖首次实测。"),
                "claim": claim_view(claim),
            })
        claim.measured_kpa = body.slip_stop_kpa
        claim.measured_by = actor
        claim.measured_at = _now()
        claim.note = body.note
        record(db, actor, "sample_measured", claim.id)
        response = claim_view(claim)
        refreshed = refresh_runs(db, claim.dataset_id, actor)
    return {**response, "run_refreshed": refreshed, "duplicate_ignored": False}


def live_sheet(db, run):
    """Sheet rebuilt from the dataset, the run parameter and the measurements."""
    dataset = datasets.require(db, run.dataset_id)
    measured = bench.measurements(scoped_claims(db, dataset))
    result = analyze(dataset.rows, run.parameter, measured)
    sheet = press_sheet(result["rows"])
    return {**sheet, "calibration": result["calibration"]}


def scoped_claims(db, dataset):
    ids = {row["sample_id"] for row in dataset.rows}
    return [claim for claim in bench.claims_for(db, dataset_id=dataset.id) if claim.sample_id in ids]


def refresh_runs(db, dataset_id, actor):
    """Rebuild every succeeded snapshot of the dataset after a measurement."""
    dataset = datasets.require(db, dataset_id)
    measured = bench.measurements(scoped_claims(db, dataset))
    refreshed = False
    runs = db.scalars(
        select(Run).where(Run.dataset_id == dataset.id, Run.status == Stage.SUCCEEDED.value)
    )
    for run in runs:
        try:
            result = analyze(dataset.rows, run.parameter, measured)
        except ValueError:
            continue
        result["plan_hint"] = plan_hint(dataset.rows, run.parameter, measured)
        run.result = result
        if run.artifact:
            rewrite_artifact(run, result)
        record(db, actor, "run_refreshed", run.id)
        refreshed = True
    return refreshed


def rewrite_artifact(run, result):
    from src.config.settings import ARTIFACTS
    from src.services.exports import result_keys
    from src.utils.csv_data import render_csv

    path = ARTIFACTS / run.artifact
    temporary = path.with_suffix(".tmp")
    temporary.write_text("\ufeff" + render_csv(result["rows"], result_keys(), protect=True),
                         encoding="utf-8")
    temporary.replace(path)


def list_claims(dataset_id=None, run_id=None):
    from src.config.settings import Session

    with Session.begin() as db:
        query = select(Claim).order_by(Claim.claimed_at.desc(), Claim.id)
        if dataset_id is not None:
            query = query.where(Claim.dataset_id == dataset_id)
        if run_id is not None:
            query = query.where(Claim.run_id == run_id)
        return [claim_view(claim) for claim in db.scalars(query)]
