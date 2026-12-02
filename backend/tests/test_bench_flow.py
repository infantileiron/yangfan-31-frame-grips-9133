"""Integration tests for the daily bench claim loop.

These need the same PostgreSQL and Redis as the app.  Point DATABASE_URL,
REDIS_URL, JWT_SECRET, JWT_ISSUER and ARTIFACTS_DIR at a scratch instance (for
example the Compose services), then run ``pytest tests`` from ``backend/``.
"""
import os
import time

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")

if not os.environ.get("DATABASE_URL"):
    pytest.skip("需要设置 DATABASE_URL / REDIS_URL 才能运行接口测试。", allow_module_level=True)

from fastapi.testclient import TestClient  # noqa: E402
from sqlalchemy import text  # noqa: E402

from migrations.bootstrap import migrate  # noqa: E402
from src.config.settings import Session, engine  # noqa: E402
from src.main import app  # noqa: E402
from src.services.executor import claim as next_job, execute  # noqa: E402


@pytest.fixture(scope="module")
def client():
    migrate(engine)
    with TestClient(app) as client:
        token = client.post("/api/auth/login", json={
            "email": "analyst@demo.local", "password": "Yangfan-demo-2026",
        }).json()["token"]
        client.headers["Authorization"] = f"Bearer {token}"
        yield client


def drain():
    """Run queued jobs inline so the tests do not depend on a live worker."""
    for _ in range(20):
        job = next_job()
        if job is None:
            return
        execute(job)


def submit_run(client):
    dataset = client.get("/api/datasets").json()[0]
    created = client.post("/api/runs", json={
        "dataset_id": dataset["id"], "label": "换批垫料复核", "parameter": 0.8,
    }).json()["id"]
    deadline = time.time() + 20
    while time.time() < deadline:
        drain()
        detail = client.get(f"/api/runs/{created}").json()
        if detail["status"] in {"succeeded", "failed"}:
            break
    assert detail["status"] == "succeeded", detail
    return created


@pytest.fixture(scope="module")
def run_id(client):
    return submit_run(client)


@pytest.fixture(autouse=True)
def clean_claims():
    with Session.begin() as db:
        db.execute(text("DELETE FROM claims"))
        db.execute(text("DELETE FROM bench_days"))
    yield


def test_plan_offers_a_claim_with_a_basis(client, run_id):
    plan = client.get("/api/domain/bench-plan").json()
    assert plan["run_id"] == run_id
    assert plan["bench"]["daily_slots"] == 3
    assert plan["bench"]["timezone"] == "Asia/Shanghai"
    assert plan["decision"] == "claim"
    assert plan["basis"]
    assert plan["sample"]["cohort"]
    assert plan["sample"]["expected_gain"] >= 0.5


def test_claims_never_exceed_three_per_beijing_day(client, monkeypatch):
    plan = client.get("/api/domain/bench-plan").json()
    assert plan["decision"] == "claim"
    sample_id = plan["sample"]["sample_id"]
    claim = client.post("/api/domain/bench-claims", json={"sample_id": sample_id}).json()
    assert claim["slot"] == 1
    # The single demo batch has one crossing frame; fill the rest of the day
    # with bookings made directly, as if other crews had already claimed.
    from src.business import bench as bench_rules
    from src.models.bench_day import BenchDay

    with Session.begin() as db:
        counter = db.get(BenchDay, claim["bench_day"])
        counter.booked = 3
    too_many = client.post("/api/domain/bench-claims", json={"sample_id": sample_id})
    assert too_many.status_code == 409
    state = client.get("/api/domain/bench-plan").json()
    assert state["bench"]["remaining_today"] == 0
    assert state["decision"] in {"wait", "stop"}


def test_claim_must_be_the_recommended_sample(client):
    plan = client.get("/api/domain/bench-plan").json()
    recommended = plan["sample"]["sample_id"]
    other = next(option["sample_id"] for option in plan["options"]
                 if option["sample_id"] != recommended)
    response = client.post("/api/domain/bench-claims", json={"sample_id": other})
    assert response.status_code == 409
    assert response.json()["detail"]["recommended"] == recommended


def test_pending_claim_holds_a_slot_and_blocks_a_second_claim(client):
    plan = client.get("/api/domain/bench-plan").json()
    sample_id = plan["sample"]["sample_id"]
    assert client.post("/api/domain/bench-claims", json={"sample_id": sample_id}).status_code == 201
    assert client.post("/api/domain/bench-claims", json={"sample_id": sample_id}).status_code == 409
    state = client.get("/api/domain/bench-plan").json()
    assert state["decision"] == "wait"
    assert "已领未测" in state["basis"]
    assert state["bench"]["booked_today"] == 1


def test_only_claimable_frames_can_be_claimed(client):
    plan = client.get("/api/domain/bench-plan").json()
    not_claimable = next(
        item for item in plan["ready"] if item["decision"] == "换背衬或扩大垫面")
    response = client.post("/api/domain/bench-claims",
                           json={"sample_id": not_claimable["sample_id"]})
    assert response.status_code == 409
    unknown = client.post("/api/domain/bench-claims", json={"sample_id": "NO-SUCH"})
    assert unknown.status_code == 422


def test_measurement_books_once_and_refreshes_the_sheet(client, run_id):
    plan = client.get("/api/domain/bench-plan").json()
    sample_id = plan["sample"]["sample_id"]
    claim = client.post("/api/domain/bench-claims", json={"sample_id": sample_id}).json()
    first = client.post(f"/api/domain/bench-claims/{claim['id']}/measure",
                        json={"slip_stop_kpa": 12.0})
    assert first.status_code == 200
    assert first.json()["run_refreshed"] is True
    retry = client.post(f"/api/domain/bench-claims/{claim['id']}/measure",
                        json={"slip_stop_kpa": 12.0})
    assert retry.status_code == 200
    assert retry.json()["duplicate_ignored"] is True
    conflict = client.post(f"/api/domain/bench-claims/{claim['id']}/measure",
                           json={"slip_stop_kpa": 9.0})
    assert conflict.status_code == 409
    rows = client.get(f"/api/domain/frame-press-sheet/{run_id}").json()["rows"]
    measured = next(row for row in rows if row["sample_id"] == sample_id)
    assert measured["estimate_source"] == "实测"
    claims = client.get("/api/domain/bench-claims").json()
    assert [item["measured_kpa"] for item in claims] == [12.0]


def test_viewer_cannot_claim_or_measure(client, run_id):
    token = client.post("/api/auth/login", json={
        "email": "viewer@demo.local", "password": "Yangfan-demo-2026",
    }).json()["token"]
    headers = {"Authorization": f"Bearer {token}"}
    plan = client.get("/api/domain/bench-plan").json()
    claimed = client.post("/api/domain/bench-claims",
                          json={"sample_id": plan["sample"]["sample_id"]}, headers=headers)
    assert claimed.status_code == 403
    claim = client.post("/api/domain/bench-claims",
                        json={"sample_id": plan["sample"]["sample_id"]}).json()
    measured = client.post(f"/api/domain/bench-claims/{claim['id']}/measure",
                           json={"slip_stop_kpa": 12.0}, headers=headers)
    assert measured.status_code == 403


def test_plan_hint_written_by_worker_matches_the_api(client):
    # A fresh run with no measurements: the hint is the snapshot the worker
    # stores, and the API rebuilds the same projection on demand.
    created = submit_run(client)
    hint = client.get(f"/api/runs/{created}").json()["result"]["plan_hint"]
    plan = client.get("/api/domain/bench-plan").json()
    assert hint["stop_gain"] == 0.5
    assert hint["decision"] == "claim"
    assert hint["sample_id"] == plan["options"][0]["sample_id"]
    assert hint["expected_gain"] == plan["options"][0]["expected_gain"]


def test_concurrent_claims_share_the_last_slot_without_overflow(client):
    from concurrent.futures import ThreadPoolExecutor

    from src.models.bench_day import BenchDay

    plan = client.get("/api/domain/bench-plan").json()
    sample_id = plan["sample"]["sample_id"]
    with Session.begin() as db:
        db.add(BenchDay(bench_day=__import__("datetime").date(2026, 12, 3), booked=2))
    with ThreadPoolExecutor(max_workers=5) as pool:
        responses = list(pool.map(
            lambda _: client.post("/api/domain/bench-claims", json={"sample_id": sample_id}),
            range(5),
        ))
    codes = sorted(response.status_code for response in responses)
    assert codes == [201, 409, 409, 409, 409]
    with Session.begin() as db:
        counter = db.get(BenchDay, __import__("datetime").date(2026, 12, 3))
        assert counter.booked == 3


def test_counter_is_per_beijing_day(client):
    from datetime import date

    from src.business import bench as bench_rules

    with Session.begin() as db:
        first = bench_rules.lock_day(db, date(2026, 12, 3))
        first.booked = 3
    with Session.begin() as db:
        next_day = bench_rules.lock_day(db, date(2026, 12, 4))
        assert next_day.booked == 0
        assert bench_rules.booked(db, date(2026, 12, 3)) == 3


def test_measurement_refreshes_csv_export(client):
    created = submit_run(client)
    plan = client.get("/api/domain/bench-plan").json()
    sample_id = plan["sample"]["sample_id"]
    claim = client.post("/api/domain/bench-claims", json={"sample_id": sample_id}).json()
    client.post(f"/api/domain/bench-claims/{claim['id']}/measure", json={"slip_stop_kpa": 12.0})
    exported = client.get(f"/api/runs/{created}/csv").text
    assert sample_id in exported
    assert "实测" in exported
    again = client.get(f"/api/runs/{created}").json()
    assert again["result"]["rows"]
    row = next(item for item in again["result"]["rows"] if item["sample_id"] == sample_id)
    assert row["estimate_source"] == "实测"


def test_claim_response_reports_the_remaining_slots(client):
    plan = client.get("/api/domain/bench-plan").json()
    sample_id = plan["sample"]["sample_id"]
    claim = client.post("/api/domain/bench-claims", json={"sample_id": sample_id}).json()
    assert claim["bench"]["remaining_today"] == 2
    assert claim["next"]["decision"] == "wait"
    assert claim["next"]["sample_id"] is None
    # The pending claim blocks the next pick until it is measured.
    state = client.get("/api/domain/bench-plan").json()
    assert state["bench"]["remaining_today"] == 2
    assert state["decision"] == "wait"
