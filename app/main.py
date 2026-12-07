"""FastAPI training-replay service for cooling-station shift changes."""

from __future__ import annotations

import math
import time
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import JSONResponse, FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field, field_validator

from .replay import EpisodeSequenceError, ReplayBuffer, ValidationStoreError
from .settings import settings

BASE_DIR = Path(__file__).resolve().parent.parent
STATIC_DIR = BASE_DIR / "static"

app = FastAPI(
    title="冷站换档训练回放服务",
    description="采集器入池 -> 连续四步片段 -> 加权抽批 -> TD 误差回写",
    version="1.1.0",
)

buffer = ReplayBuffer(
    capacity=settings.buffer_capacity,
    validation_max_records=settings.episode_registry_max,
)

SKIP_MESSAGES = {
    "fragment_not_in_buffer": "片段已不在缓冲池中，回报被跳过",
    "stale_update_step": "模型更新步号不大于上次生效值，回报被跳过",
    "negative_update_step": "模型更新步号不能为负，回报被跳过",
    "invalid_update_step": "模型更新步号非法，回报被跳过",
}

VALIDATION_STORE_MESSAGE = (
    "回合校验记录读写失败，本步未入池、未触发淘汰，请重试；"
    "已有片段与回合进度保持不变，训练器仍可抽批和回写 TD 误差"
)


@app.exception_handler(ValidationStoreError)
async def validation_store_error_handler(
    request: Request, exc: ValidationStoreError
) -> JSONResponse:
    """Safety net for validation-ledger I/O failures on any route."""
    return JSONResponse(
        status_code=503,
        content={
            "detail": str(exc),
            "error": "validation_store_unavailable",
            "retryable": True,
            "message": VALIDATION_STORE_MESSAGE,
        },
    )


class StepReport(BaseModel):
    model_config = ConfigDict(extra="forbid")

    episode_id: str = Field(min_length=1, max_length=256, description="回合编号")
    step_index: int = Field(ge=0, description="回合内的步号，从 0 起依次递增")
    chiller_mode: int | str = Field(description="冷机档位")
    temp_before: float = Field(description="换档前水温")
    temp_after: float = Field(description="换档后水温")
    reward: float = Field(description="奖励")
    done: bool = Field(default=False, description="是否本回合末步")

    @field_validator("temp_before", "temp_after", "reward")
    @classmethod
    def _finite(cls, value: float) -> float:
        if not math.isfinite(value):
            raise ValueError("must be a finite number")
        return value


class SampleRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    batch_size: int = Field(default=8, ge=1, le=100_000, description="批大小")


class ErrorReport(BaseModel):
    model_config = ConfigDict(extra="forbid")

    fragment_id: int = Field(ge=1, description="片段唯一编号")
    td_error: float = Field(description="TD 误差")
    update_step: int = Field(ge=0, description="模型更新步号")

    @field_validator("td_error")
    @classmethod
    def _finite(cls, value: float) -> float:
        if not math.isfinite(value):
            raise ValueError("must be a finite number")
        return value


class ErrorBatch(BaseModel):
    model_config = ConfigDict(extra="forbid")

    reports: list[ErrorReport] = Field(min_length=1, max_length=100_000)


@app.middleware("http")
async def add_timing(request: Request, call_next):
    started = time.perf_counter()
    response = await call_next(request)
    response.headers["X-Process-Time-Ms"] = f"{(time.perf_counter() - started) * 1000:.3f}"
    return response


def _timed(result: dict[str, Any], started: float) -> dict[str, Any]:
    result["elapsed_ms"] = round((time.perf_counter() - started) * 1000, 3)
    return result


def _error_result(result: dict[str, Any]) -> dict[str, Any]:
    result.setdefault("message", SKIP_MESSAGES.get(result.get("reason", ""), ""))
    return result


@app.get("/api/health")
def health() -> dict[str, Any]:
    return {
        "status": "ok",
        "capacity": buffer.capacity,
        "max_capacity": ReplayBuffer.MAX_CAPACITY,
        "validation_records": buffer.registry.size(),
        "validation_max_records": buffer.registry.capacity,
    }


@app.post("/api/steps", summary="采集器上报一步")
def report_step(step: StepReport) -> dict[str, Any]:
    started = time.perf_counter()
    try:
        result = buffer.add_step(**step.model_dump())
    except EpisodeSequenceError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except ValidationStoreError as exc:
        # Retryable infrastructure failure: add_step validated before any
        # pool mutation, so the step is not in the pool and no eviction ran.
        raise HTTPException(
            status_code=503,
            detail={
                "error": "validation_store_unavailable",
                "retryable": True,
                "message": VALIDATION_STORE_MESSAGE,
                "reason": str(exc),
            },
        ) from exc
    return _timed(result, started)


@app.post("/api/steps/batch", summary="采集器批量上报（可交错回合）")
def report_steps(steps: list[StepReport]) -> dict[str, Any]:
    if len(steps) > 10_000:
        raise HTTPException(status_code=413, detail="单批上报不能超过 10000 步")
    started = time.perf_counter()
    accepted: list[dict[str, Any]] = []
    for index, step in enumerate(steps):
        try:
            accepted.append(buffer.add_step(**step.model_dump()))
        except EpisodeSequenceError as exc:
            # Steps accepted earlier in the batch are already committed and
            # are NOT rolled back; the conflict step itself never entered the
            # pool and did not trigger eviction.
            raise HTTPException(
                status_code=409,
                detail={
                    "index": index,
                    "error": str(exc),
                    "retryable": False,
                    "accepted_before_error": accepted,
                },
            ) from exc
        except ValidationStoreError as exc:
            # Same no-rollback semantics for a retryable ledger failure.
            raise HTTPException(
                status_code=503,
                detail={
                    "index": index,
                    "error": "validation_store_unavailable",
                    "retryable": True,
                    "message": VALIDATION_STORE_MESSAGE,
                    "reason": str(exc),
                    "accepted_before_error": accepted,
                },
            ) from exc
    total_created = sum(len(r["fragments_created"]) for r in accepted)
    return _timed(
        {
            "accepted": len(accepted),
            "fragments_created": total_created,
            "results": accepted,
        },
        started,
    )


@app.post("/api/samples", summary="训练器抽批")
def draw_batch(request: SampleRequest) -> dict[str, Any]:
    started = time.perf_counter()
    result = buffer.sample_batch(request.batch_size)
    if result is None:
        return _timed(
            {
                "samples": [],
                "batch_size": request.batch_size,
                "waiting_for_data": True,
                "message": "当前没有可抽取的片段，请继续采集",
            },
            started,
        )
    return _timed(result, started)


@app.post("/api/td-errors", summary="回写单条 TD 误差")
def report_error(report: ErrorReport) -> dict[str, Any]:
    started = time.perf_counter()
    return _timed(_error_result(buffer.report_error(**report.model_dump())), started)


@app.post("/api/td-errors/batch", summary="批量回写 TD 误差")
def report_errors(batch: ErrorBatch) -> dict[str, Any]:
    started = time.perf_counter()
    results = [_error_result(buffer.report_error(**r.model_dump())) for r in batch.reports]
    return _timed(
        {
            "reports": results,
            "applied": sum(1 for r in results if r["applied"]),
            "skipped": sum(1 for r in results if not r["applied"]),
        },
        started,
    )


@app.get("/api/state", summary="缓冲池快照")
def state(
    fragment_limit: int = Query(default=0, ge=0, le=2000, description="返回的片段条数上限"),
) -> dict[str, Any]:
    started = time.perf_counter()
    return _timed(buffer.snapshot(fragment_limit=fragment_limit), started)


@app.get("/api/fragments/{fragment_id}", summary="查看单个片段")
def fragment(fragment_id: int) -> dict[str, Any]:
    detail = buffer.fragment_detail(fragment_id)
    if detail is None:
        raise HTTPException(status_code=404, detail="片段不在缓冲池中")
    return detail


@app.post("/api/reset", summary="清空缓冲池（演示用）")
def reset() -> dict[str, Any]:
    started = time.perf_counter()
    buffer.reset()
    return _timed({"reset": True}, started)


@app.get("/", include_in_schema=False)
def index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
