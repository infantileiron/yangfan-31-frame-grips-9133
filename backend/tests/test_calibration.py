import math
from datetime import date, datetime, timezone


from src.business.bench import beijing_day, status
from src.business.calibration import BIAS_PRIOR, INTERVAL_Z, STOP_GAIN, Calibration
from src.business.demo import demo_rows
from src.business.fitting import PressureModel
from src.business.grades import partition
from src.business.press_sheet import press_sheet, sheet_row
from src.business.selection import plan_hint, project

PENDING = {"BY-P01": 3.0, "BY-P02": 8.5, "BY-P03": 15.0, "BY-P04": 5.0, "BY-P05": 11.0}


def analyzed(measurements=()):
    rows = demo_rows()
    training, holdout, candidates = partition(rows)
    return PressureModel(training), holdout, candidates, Calibration(
        PressureModel(training), holdout, candidates, measurements)


def test_bias_prior_encodes_thin_high_thick_low():
    assert BIAS_PRIOR["薄衬"][0] < 0
    assert BIAS_PRIOR["厚衬"][0] > 0
    assert BIAS_PRIOR["裸背"][0] == 0


def test_measurement_pulls_grade_bias_and_shrinks_sd():
    model, _, candidates, cold = analyzed()
    _, _, _, warm = analyzed([{"sample_id": "BY-P05", "slip_stop_kpa": 11.0}])
    candidate = next(row for row in candidates if row["sample_id"] == "BY-P05")
    raw = model.predict(candidate)
    # A measured 11 kPa moves the thick-backing bias toward 11 − old estimate.
    assert warm.bias_n["厚衬"] == 1
    assert warm.bias_sd["厚衬"] < cold.bias_sd["厚衬"]
    assert 0.8 < warm.bias_mean["厚衬"] < 11.0 - raw
    assert raw < 11.0


def test_crossing_interval_waits_and_does_not_get_a_force():
    _, _, candidates, calibration = analyzed()
    row = next(r for r in candidates if r["sample_id"] == "BY-P05")
    assessment = calibration.assess(row, 0.8)
    assert assessment["decision"] == "等待补测"
    assert assessment["low"] <= row["surface_limit_kpa"] < assessment["high"]
    sheet = sheet_row(row, assessment)
    assert sheet["trial_force_n"] is None
    assert "跨过压痕限值" in sheet["reason"]


def test_thin_prior_lowers_estimate_and_thick_prior_raises_it():
    model, holdout, candidates, calibration = analyzed()
    for sample_id, grade in (("BY-P04", "薄衬"), ("BY-P05", "厚衬")):
        row = next(r for r in candidates if r["sample_id"] == sample_id)
        raw = model.predict(row)
        estimate = calibration.assess(row, 0.8)["estimate"]
        if grade == "薄衬":
            assert estimate < raw
        else:
            assert estimate > raw


def test_measured_frame_is_judged_by_the_measurement():
    _, _, candidates, calibration = analyzed([{"sample_id": "BY-P03", "slip_stop_kpa": 12.0}])
    row = next(r for r in candidates if r["sample_id"] == "BY-P03")
    assessment = calibration.assess(row, 0.8)
    assert assessment["source"] == "实测"
    assert assessment["decision"] == "安排样框预压"
    # Two-sided interval around the measurement plus the buffer, not the old
    # extrapolation, so the band stays within the measurement noise.
    centre = 12.0 + 0.8
    assert assessment["low"] <= centre <= assessment["high"]
    assert assessment["high"] - assessment["low"] < 1.0


def test_out_of_range_frame_needs_a_coupon_and_can_be_claimed():
    _, _, candidates, calibration = analyzed()
    row = next(r for r in candidates if r["sample_id"] == "BY-P03")
    assessment = calibration.assess(row, 0.8)
    assert assessment["decision"] == "补做试片"
    assert "超历史范围" in assessment["reason"]


def test_recommendation_maximises_expected_frames_judged():
    projected = project(demo_rows(), 0.8, [])
    assert projected["stop"]["stop"] is False
    best = projected["recommended"]
    assert best["expected_gain"] == max(option["expected_gain"] for option in projected["options"])
    assert best["expected_gain"] >= STOP_GAIN
    # A measurement always settles the claimed frame itself.
    assert best["expected_judged_after"] >= 1.0


def test_gain_counts_same_grade_cohort_not_other_grades():
    projected = project(demo_rows(), 0.8, [])
    for option in projected["options"]:
        for member in option["cohort"]:
            row = next(r for r in projected["candidates"] if r["sample_id"] == member["sample_id"])
            assert row["backing_grade"] == option["backing_grade"]


def test_stop_when_nothing_crosses_the_limit():
    measured = [{"sample_id": sample_id, "slip_stop_kpa": value} for sample_id, value in PENDING.items()]
    projected = project(demo_rows(), 0.8, measured)
    assert projected["recommended"] is None
    assert projected["stop"]["stop"] is True
    hint = plan_hint(demo_rows(), 0.8, measured)
    assert hint["decision"] == "stop"
    assert hint["sample_id"] is None


def test_plan_hint_matches_projection():
    measurements = [{"sample_id": "BY-P05", "slip_stop_kpa": 11.1}]
    hint = plan_hint(demo_rows(), 0.8, measurements)
    projected = project(demo_rows(), 0.8, measurements)
    assert hint["sample_id"] == projected["recommended"]["sample_id"]
    assert hint["decision"] == ("stop" if projected["stop"]["stop"] else "claim")


def test_sheet_keeps_waiting_frames_out_of_bench_setup():
    _, _, candidates, calibration = analyzed()
    rows = [sheet_row(row, calibration.assess(row, 0.8)) for row in candidates]
    sheet = press_sheet(rows)
    bench = {item["sample_id"] for item in sheet["bench_setup"]}
    for row in rows:
        assert (row["sample_id"] in bench) == (row["decision"] == "安排样框预压")


def test_beijing_day_boundary():
    assert beijing_day(datetime(2026, 12, 2, 15, 59, tzinfo=timezone.utc)) == date(2026, 12, 2)
    assert beijing_day(datetime(2026, 12, 2, 16, 0, tzinfo=timezone.utc)) == date(2026, 12, 3)
    assert beijing_day(datetime(2026, 12, 3, 15, 59, tzinfo=timezone.utc)) == date(2026, 12, 3)


def test_status_only_distinguishes_pending_and_measured():
    class Claim:
        measured_kpa = None

    assert status(Claim()) == "pending"
    Claim.measured_kpa = 9.0
    assert status(Claim()) == "measured"


def test_interval_is_wider_than_point_estimate():
    _, _, candidates, calibration = analyzed()
    row = next(r for r in candidates if r["sample_id"] == "BY-P05")
    assessment = calibration.assess(row, 0.8)
    assert assessment["low"] < assessment["high"]
    assert assessment["low"] <= assessment["proposed"] <= assessment["high"]
    assert math.isclose(assessment["high"] - assessment["low"],
                        round(2 * INTERVAL_Z * assessment["sd"], 1), abs_tol=0.2)
