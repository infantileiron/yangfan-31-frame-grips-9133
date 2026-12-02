"""Project the bench plan from stored inputs.

Everything here is a pure function of the dataset, the run parameter and the
recorded bench measurements, so rebuilding the plan on every request gives the
same answer as the hint written when the run finished.
"""

import math

from .calibration import CLAIMABLE, MEASUREMENT_SD, STOP_GAIN, Calibration, judged
from .fitting import PressureModel
from .grades import partition


def rebuild(dataset_rows):
    training, holdout, candidates = partition(dataset_rows)
    return PressureModel(training), holdout, candidates


def project(dataset_rows, parameter, measurements):
    model, holdout, candidates = rebuild(dataset_rows)
    calibration = Calibration(model, holdout, candidates, measurements)
    assessments = {row["sample_id"]: calibration.assess(row, parameter) for row in candidates}
    waiting = [row for row in candidates if assessments[row["sample_id"]]["decision"] == "等待补测"]

    options = [
        _option(row, assessments, calibration, parameter, waiting)
        for row in candidates
        if assessments[row["sample_id"]]["decision"] in CLAIMABLE
    ]
    options.sort(key=lambda item: (-(item["expected_judged_after"] - item["expected_judged_now"]),
                                   -item["expected_judged_after"], item["sample_id"]))
    recommended = options[0] if options else None
    if recommended is None:
        stop = {"stop": True, "reason": "没有跨过压痕限值、可再测的样框，停止领片。"}
    elif recommended["expected_gain"] < STOP_GAIN:
        stop = {"stop": True,
                "reason": (f"最值得测的 {recommended['sample_id']} 预计只让 "
                           f"{recommended['expected_gain']:.2f} 个样框由判不清变为判清，"
                           f"低于 {STOP_GAIN:g} 的门槛，再测也不划算，停止领片。")}
    else:
        stop = {"stop": False,
                "reason": (f"预计测 {recommended['sample_id']} 后可让 "
                           f"{recommended['expected_judged_after']:.2f} 个同批样框判清，"
                           f"高于当前 {recommended['expected_judged_now']:.2f} 个，"
                           f"增量为 {recommended['expected_gain']:.2f}。")}
    return {
        "parameter": parameter,
        "assessments": assessments,
        "candidates": candidates,
        "waiting": waiting,
        "options": options,
        "recommended": recommended,
        "stop": stop,
        "calibration": calibration,
    }


def _option(row, assessments, calibration, parameter, waiting):
    grade = row["backing_grade"]
    cohort = [other for other in waiting if other["backing_grade"] == grade]
    outside = bool(calibration.model.outside(row))
    after_bias_sd = calibration.after_measurement_sd(grade, outside=outside)
    forecast_sd = math.hypot(calibration.grade_residual(grade), after_bias_sd)
    now_sd = math.hypot(calibration.grade_residual(grade), calibration.bias_sd[grade])

    judged_now = 0.0
    judged_after = 0.0
    members = []
    for other in cohort:
        other_assessment = assessments[other["sample_id"]]
        limit = other["surface_limit_kpa"]
        before = judged(other_assessment["estimate"], limit, parameter, now_sd)
        if other["sample_id"] == row["sample_id"]:
            after = judged(other_assessment["estimate"], limit, parameter, MEASUREMENT_SD)
        else:
            after = judged(other_assessment["estimate"], limit, parameter, forecast_sd)
        judged_now += before
        judged_after += after
        members.append({
            "sample_id": other["sample_id"], "frame": other["frame"],
            "probability_now": round(before, 3), "probability_after": round(after, 3),
        })
    if assessments[row["sample_id"]]["decision"] == "补做试片":
        judged_after += 1.0
        members.append({"sample_id": row["sample_id"], "frame": row["frame"],
                        "probability_now": 0.0, "probability_after": 1.0})
    members.sort(key=lambda item: (-item["probability_after"], item["sample_id"]))
    own = assessments[row["sample_id"]]
    return {
        "sample_id": row["sample_id"], "frame": row["frame"], "backing_grade": grade,
        "load_g": row["coupon_load_g"], "fabric_mm": row["fabric_mm"],
        "surface_limit_kpa": row["surface_limit_kpa"],
        "raw_prediction_kpa": round(calibration.model.predict(row), 3),
        "estimate_kpa": round(own["estimate"], 3) if own["estimate"] is not None else None,
        "interval_low_kpa": own["low"], "interval_high_kpa": own["high"],
        "summaries": {
            "grade_measurements": calibration.bias_n[grade],
            "grade_bias_kpa": round(calibration.bias_mean[grade], 3),
            "grade_bias_sd_kpa": round(calibration.bias_sd[grade], 3),
            "post_measurement_bias_sd_kpa": round(after_bias_sd, 3),
            "outside_range": outside,
        },
        "cohort_size": len(members),
        "expected_judged_now": round(judged_now, 3),
        "expected_judged_after": round(judged_after, 3),
        "expected_gain": round(judged_after - judged_now, 3),
        "cohort": members,
    }


def plan_hint(dataset_rows, parameter, measurements):
    """Worker-side snapshot of the plan; the API rebuilds it from the same inputs."""
    projected = project(dataset_rows, parameter, measurements)
    recommended = projected["recommended"]
    return {
        "decision": "stop" if projected["stop"]["stop"] else "claim",
        "basis": projected["stop"]["reason"],
        "sample_id": recommended["sample_id"] if recommended else None,
        "expected_gain": recommended["expected_gain"] if recommended else None,
        "expected_judged_after": recommended["expected_judged_after"] if recommended else None,
        "stop_gain": STOP_GAIN,
    }
