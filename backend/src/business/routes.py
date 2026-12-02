from fastapi import APIRouter, Depends, HTTPException, Query

from src.config.settings import Session
from src.constants.workflow import Stage
from src.routes.dependencies import operator
from src.schemas.requests import ClaimRequest, MeasureRequest
from src.services import claims
from src.services.runs import require

router = APIRouter()

def dataset_id(parameter: str | None = Query(None, min_length=36, max_length=36)):
    return parameter


@router.get("/domain/frame-press-sheet/{run_id}", summary="读取样框三段加载表和需补试片的展框")
def read_press_sheet(run_id: str):
    with Session() as db:
        run = require(db, run_id)
        if run.status != Stage.SUCCEEDED.value or run.result is None:
            raise HTTPException(409, "计算完成后才能生成台架预压表。")
        try:
            sheet = claims.live_sheet(db, run)
        except ValueError as exc:
            raise HTTPException(409, str(exc)) from exc
        return {"run_id": run.id, **sheet, "notes": run.result.get("notes", [])}


@router.get("/domain/bench-plan", summary="给出可领试片、选择依据和停止提示")
def bench_plan(scope: str | None = Depends(dataset_id)):
    with Session() as db:
        run = claims.require_active_run(db, scope)
        return claims.plan_payload(db, run)


@router.get("/domain/bench-claims", summary="列出领片与实测入账记录")
def bench_claims(scope: str | None = Depends(dataset_id), run_id: str | None = None):
    with Session() as db:
        if run_id is not None:
            require(db, run_id)
        return claims.list_claims(dataset_id=scope, run_id=run_id)


@router.post("/domain/bench-claims", status_code=201, summary="按建议领取下一片试片")
def create_bench_claim(body: ClaimRequest, account=Depends(operator)):
    return claims.claim_sample(body.sample_id, account.email, dataset_id=body.dataset_id)


@router.post("/domain/bench-claims/{claim_id}/measure", summary="回传试片实测停滑压强")
def measure_bench_claim(claim_id: str, body: MeasureRequest, account=Depends(operator)):
    return claims.measure(claim_id, body, account.email)
