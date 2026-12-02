from .calibration import Calibration
from .fitting import PressureModel
from .grades import partition
from .press_sheet import press_sheet, sheet_row


def analyze(rows, parameter, measurements=()):
    training, holdout, candidates = partition(rows)
    model = PressureModel(training)
    metrics = model.evaluate(holdout)
    calibration = Calibration(model, holdout, candidates, measurements)
    assessments = {row["sample_id"]: calibration.assess(row, parameter) for row in candidates}
    output = [sheet_row(row, assessments[row["sample_id"]]) for row in candidates]
    sheet = press_sheet(output)
    return {
        "summary": (
            f"{len(output)} 个待压展框，{len(sheet['bench_setup'])} 个可排台架预压，"
            f"{len(sheet['manual_queue'])} 个需补做试片或换背衬。"
        ),
        "rows": sheet["rows"], "metrics": metrics,
        "calibration": calibration.summary(),
        "notes": [
            "累计标记仅应用于固定四级背衬，训练或留出缺档需要补测。",
            "换批垫料后旧模型仅作基准，按背衬档用实测停滑压强校正偏差；"
            "改动前薄衬估得偏高、厚衬估得偏低，故薄衬先验为负、厚衬为正。",
            "试片停滑压强加预留值后向上取至 0.1 kPa；90% 预压区间整体落在压痕限值内才安排预压，"
            "整体超过限值才换背衬或扩大垫面，跨过限值的样框等实测。",
            "力值用于样框台架，按垫片有效接触面积计算，展件装框由人工复验。",
        ],
    }
