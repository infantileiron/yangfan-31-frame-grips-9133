"""Calibrate the old model's stopping-pressure estimates with bench measurements.

After a bedding batch change the old model is suspected to overestimate the
stopping pressure on thin backing and underestimate it on thick backing.  The
calibration keeps one additive bias per backing grade::

    bias = measured_slip_stop_kpa - old_model_prediction_kpa

A positive bias therefore means the old model was too low.  Each grade starts
from a documented prior and is updated with every in-batch bench measurement.
The posterior standard deviation is combined with the holdout residual of the
grade to build a pre-press interval.  A frame is only judged when that whole
interval stays on one side of the indentation limit.
"""

import math

from .grades import GRADES
from .press_sheet import tenth_up

# 90 % two-sided normal interval.  Exposed in the API notes so downstream can
# explain why a frame is still waiting for a coupon.
INTERVAL_Z = 1.645

# Bench measurement noise for a directly measured coupon (kPa).
MEASUREMENT_SD = 0.1

# A frame must be expected to clear as a whole before another coupon is worth
# claiming.  Kept in one place because the interface reports the stop rule.
STOP_GAIN = 0.5

# Decisions that still call for a bench coupon: an interval crossing the limit
# and a frame beyond the training range both need one before anything is set.
CLAIMABLE = ("等待补测", "补做试片")

# Prior (mean, sd) of the additive bias, in the order of the backing grades.
# The brief says thin backing is probably overestimated and thick backing
# underestimated, so thin starts negative and thick positive.  Bare backing is
# the reference.  The wide sd encodes that the direction is a suspicion, not a
# known constant; one measurement shrinks it sharply.
BIAS_PRIOR = {
    "裸背": (0.0, 0.30),
    "薄衬": (-0.80, 0.80),
    "中衬": (0.0, 0.60),
    "厚衬": (0.80, 0.80),
}

# Out-of-range coupons still carry the backing-grade bias, but extrapolation
# adds error.  Their measurements inform the bias with this wider noise.
OUTSIDE_NOISE_FACTOR = 2.0


def _phi(value):
    return 0.5 * (1.0 + math.erf(value / math.sqrt(2.0)))


def _sample_sd(values, fallback):
    if len(values) < 3:
        return fallback
    mean = sum(values) / len(values)
    variance = sum((value - mean) ** 2 for value in values) / (len(values) - 1)
    return math.sqrt(variance)


def _residual_sd(model, holdout):
    by_grade = {grade: [] for grade in GRADES}
    for row in holdout:
        if model.outside(row):
            continue
        by_grade[row["backing_grade"]].append(row["slip_stop_kpa"] - model.predict(row))
    pooled = max(_sample_sd([v for values in by_grade.values() for v in values], 0.2), 0.05)
    return {grade: max(_sample_sd(values, pooled), 0.05) for grade, values in by_grade.items()}, pooled


class Calibration:
    def __init__(self, model, holdout, candidates, measurements=()):
        self.model = model
        self.candidates = {row["sample_id"]: row for row in candidates}
        self.measured = {}
        for item in measurements:
            sample_id = item["sample_id"]
            if sample_id in self.candidates:
                self.measured[sample_id] = float(item["slip_stop_kpa"])

        self.residual_sd, self.pooled_residual_sd = _residual_sd(model, holdout)

        self.bias_mean = {}
        self.bias_sd = {}
        self.bias_precision = {}
        self.bias_n = {grade: 0 for grade in GRADES}
        for grade in GRADES:
            mean, sd = BIAS_PRIOR[grade]
            self.bias_mean[grade] = mean
            self.bias_sd[grade] = sd
            self.bias_precision[grade] = 1.0 / (sd * sd)

        for sample_id, value in sorted(self.measured.items()):
            row = self.candidates[sample_id]
            grade = row["backing_grade"]
            noise = self._noise(grade, row)
            precision = self.bias_precision[grade] + 1.0 / (noise * noise)
            weighted = (
                self.bias_mean[grade] * self.bias_precision[grade]
                + (value - self.model.predict(row)) / (noise * noise)
            )
            self.bias_mean[grade] = weighted / precision
            self.bias_precision[grade] = precision
            self.bias_sd[grade] = math.sqrt(1.0 / precision)
            self.bias_n[grade] += 1

    def grade_residual(self, grade):
        return self.residual_sd.get(grade, self.pooled_residual_sd)

    def _noise(self, grade, row):
        factor = OUTSIDE_NOISE_FACTOR if self.model.outside(row) else 1.0
        return max(self.grade_residual(grade) * factor, 0.05)

    def after_measurement_sd(self, grade, outside=False):
        noise = self.grade_residual(grade) * (OUTSIDE_NOISE_FACTOR if outside else 1.0)
        precision = self.bias_precision[grade] + 1.0 / (noise * noise)
        return math.sqrt(1.0 / precision)

    def assess(self, row, buffer_kpa):
        sample_id = row["sample_id"]
        limit = row["surface_limit_kpa"]
        grade = row["backing_grade"]
        if sample_id in self.measured:
            estimate = self.measured[sample_id]
            sd = MEASUREMENT_SD
            source = "实测"
            gap = ""
        else:
            gap = self.model.outside(row)
            if gap:
                return {
                    "sample_id": sample_id, "estimate": None, "sd": None, "gap": gap,
                    "source": "超出历史范围", "proposed": None, "low": None, "high": None,
                    "decision": "补做试片", "reason": f"{gap}超历史范围",
                }
            estimate = self.model.predict(row) + self.bias_mean[grade]
            sd = math.hypot(self.grade_residual(grade), self.bias_sd[grade])
            source = "校准估算"

        proposed = tenth_up(estimate + buffer_kpa)
        low = tenth_up(max(0.0, estimate - INTERVAL_Z * sd) + buffer_kpa)
        high = tenth_up(estimate + INTERVAL_Z * sd + buffer_kpa)
        if high <= limit:
            decision, reason = "安排样框预压", "建议预压落在试片限值内"
        elif low > limit:
            decision, reason = "换背衬或扩大垫面", "建议预压超过压痕限值"
        else:
            decision = "等待补测"
            reason = f"预压范围 {low:g}–{high:g} kPa 跨过压痕限值 {limit:g} kPa"
        return {
            "sample_id": sample_id, "estimate": estimate, "sd": sd, "gap": gap,
            "source": source, "proposed": proposed, "low": low, "high": high,
            "decision": decision, "reason": reason,
        }

    def summary(self):
        return [
            {
                "backing_grade": grade,
                "measurements": self.bias_n[grade],
                "prior_bias_kpa": BIAS_PRIOR[grade][0],
                "prior_sd_kpa": BIAS_PRIOR[grade][1],
                "bias_kpa": round(self.bias_mean[grade], 3),
                "bias_sd_kpa": round(self.bias_sd[grade], 3),
                "residual_sd_kpa": round(self.grade_residual(grade), 3),
            }
            for grade in GRADES
        ]


def judged(estimate, limit, buffer_kpa, sd):
    """Probability the post-measurement interval clears the limit.

    Both "entirely below" and "entirely above" count: either outcome tells the
    crew whether the frame can be pre-pressed.
    """
    threshold = limit - buffer_kpa
    width = INTERVAL_Z * sd
    return min(1.0, max(0.0,
        _phi((threshold - estimate - width) / sd)
        + 1.0 - _phi((threshold - estimate + width) / sd)
    ))
