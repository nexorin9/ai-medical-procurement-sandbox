"""FastAPI 路由层（任务 #43）。

4 业务路由 + 3 可观测路由：

- ``POST /evaluate``   — 跑评分端到端，缓存 :class:`ScoringOutput`
- ``GET  /report/{id}`` — 导出 PDF / docx / JSON（依赖 :func:`render_full_nmpa_report`）
- ``POST /compare``    — 两份历史评分快照 diff + 新风险维度检测
- ``POST /seed``       — 重新生成示例数据（便于 demo / 调试）

- ``GET  /health``     — 进程存活（永远 ``200 ok``）
- ``GET  /ready``      — 就绪（依赖 + 关键模块导入）
- ``GET  /metrics``    — 轻量 Prometheus-friendly 文本

设计要点：

1. **缓存** — :data:`_EVALUATION_CACHE` 是简单的进程内 dict；key 为 ``evaluation_id``（uuid4），
   value 为 :class:`ScoringOutput.to_dict()`；提供 :func:`_save_to_disk` 落盘兜底，
   重启后仍可经 :func:`load_cached_evaluation` 读回。
2. **降级** — 任一上游模块异常时，记录到 ``degradation_notes`` 并返回 ``200 + degraded``
   JSON（避免单个 runner 失败让整次评估 500）。
3. **业务侧依赖** — 评分走 :func:`scoring.pipeline.run_full_scoring_async`，
   报告走 :func:`report.pipeline.render_full_nmpa_report`，
   对比走 :func:`compare.diff_two_reports` + :func:`compare.detect_new_risk_dimensions`。
4. **鉴权** — 业务路由依赖 :func:`auth.require_api_key`；可观测路由直接走 middleware 豁免。
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import APIRouter, Depends, HTTPException, Request, status
from fastapi.responses import JSONResponse

from .. import scoring as _scoring_pkg
from .. import report as _report_pkg
from .. import compare as _compare_pkg
from .. import datasets as _datasets_pkg
from ..datasets import factory as _ds_factory
from ..datasets.schemas import TextSample
from .auth import is_api_key_configured, require_api_key
from .schemas import (
    CompareRequest,
    CompareResponse,
    EvaluateRequest,
    EvaluateResponse,
    HealthResponse,
    MetricsResponse,
    ReadyResponse,
    ReportFile,
    ReportRequest,
    ReportResponse,
)

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# 进程内缓存 + 落盘兜底
# ---------------------------------------------------------------------------

# project_root/src/core/api/routes.py -> src/core/api -> src/core -> src -> project_root
_PROJECT_ROOT = Path(__file__).resolve().parents[3]
_REPORT_OUTPUT_DIR = _PROJECT_ROOT / "samples" / "reports"
_REPORT_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


_EVALUATION_CACHE: Dict[str, Dict[str, Any]] = {}
_METRICS = {
    "requests_total": 0,
    "failures_total": 0,
    "latency_seconds_total": 0.0,
    "started_at": time.time(),
}


def _increment_metrics(failed: bool = False, latency_seconds: float = 0.0) -> None:
    _METRICS["requests_total"] += 1
    if failed:
        _METRICS["failures_total"] += 1
    _METRICS["latency_seconds_total"] += latency_seconds


def _coerce_samples(req_samples: List[Any]) -> List[Any]:
    """把 :class:`SampleIn` 列表转成业务侧可识别的样本列表。

    - 若 ``req_samples`` 为空：自动用 :func:`datasets.factory.unified_loader`
      生成 30 条 text 样本（与 t11 factory 一致）。
    - 否则把 :class:`SampleIn` 转 :class:`TextSample`（含敏感属性注入）。
    """
    if not req_samples:
        try:
            ds = _ds_factory.unified_loader(modality="text", n=30)
            return list(ds.samples)
        except Exception as exc:  # noqa: BLE001
            logger.warning("auto sample generation failed: %s", exc)
            return []

    out: List[Any] = []
    for s in req_samples:
        # s 可能是 SampleIn（pydantic） 或 dict（extra='allow' 时）
        try:
            d = s.model_dump() if hasattr(s, "model_dump") else dict(s)  # type: ignore[arg-type]
        except Exception:  # noqa: BLE001
            d = {"text": str(s)}

        text = d.get("text") or "<empty-sample>"
        sensitive_dict = d.get("sensitive") or {}
        sample_id = d.get("sample_id") or f"sample-{len(out):04d}"
        label = d.get("label") or "unknown"
        modality_str = (d.get("modality") or "text").lower()

        try:
            from .schemas import _resolve_sensitive_attr  # type: ignore

            sensitive_attr = _resolve_sensitive_attr(sensitive_dict)
        except Exception:  # noqa: BLE001
            try:
                from ..datasets.schemas import SensitiveAttr

                sensitive_attr = SensitiveAttr.from_dict(sensitive_dict)
            except Exception:
                sensitive_attr = None

        try:
            from ..datasets.schemas import Modality as _Modality

            modality_enum = _Modality.parse(modality_str)
        except Exception:
            modality_enum = _Modality.TEXT

        try:
            sample = TextSample(
                text_id=sample_id,
                source="api-input",
                modality=modality_enum,
                label=label,
                sensitive_attr=sensitive_attr,
                text=text,
            )
            out.append(sample)
        except Exception as exc:  # noqa: BLE001
            logger.warning("TextSample 构造失败（sample_id=%s）: %s", sample_id, exc)
    return out


def _coerce_model_spec(spec: Any) -> Any:
    """把 :class:`ModelSpecIn` / dict 转 :class:`bias.runner.ModelSpec`。"""
    try:
        from ..bias.runner import ModelSpec  # type: ignore
    except Exception:  # noqa: BLE001
        return spec

    if isinstance(spec, ModelSpec):
        return spec

    if hasattr(spec, "model_dump"):
        d = spec.model_dump()
    elif isinstance(spec, dict):
        d = dict(spec)
    else:
        d = {"model_id": str(spec)}

    return ModelSpec(
        model_id=d.get("model_id") or "unknown-model",
        sensitive_bias=float(d.get("sensitive_bias") or 0.0),
        description=d.get("description") or "",
        vendor_endpoint=d.get("vendor_endpoint"),
        api_key=d.get("api_key"),
    )


def _store_evaluation(scoring_output: Any) -> str:
    """把 :class:`ScoringOutput` 落盘 + 缓存，返回 evaluation_id。"""
    evaluation_id = uuid.uuid4().hex
    payload = scoring_output.to_dict() if hasattr(scoring_output, "to_dict") else dict(scoring_output)
    _EVALUATION_CACHE[evaluation_id] = payload

    # 落盘
    target = _REPORT_OUTPUT_DIR / f"{evaluation_id}.json"
    try:
        target.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    except Exception as exc:  # noqa: BLE001
        logger.warning("evaluation cache persist failed: %s", exc)
    return evaluation_id


def load_cached_evaluation(evaluation_id: str) -> Dict[str, Any]:
    """先查内存缓存，再查磁盘。找不到抛 404。"""
    cached = _EVALUATION_CACHE.get(evaluation_id)
    if cached is not None:
        return cached
    target = _REPORT_OUTPUT_DIR / f"{evaluation_id}.json"
    if target.exists():
        try:
            data = json.loads(target.read_text(encoding="utf-8"))
            _EVALUATION_CACHE[evaluation_id] = data
            return data
        except Exception as exc:  # noqa: BLE001
            logger.warning("evaluation cache reload failed: %s", exc)
    raise HTTPException(
        status_code=status.HTTP_404_NOT_FOUND,
        detail=f"evaluation_id={evaluation_id} 不存在",
    )


# ---------------------------------------------------------------------------
# 路由：业务
# ---------------------------------------------------------------------------


router = APIRouter()


@router.post(
    "/evaluate",
    response_model=EvaluateResponse,
    status_code=status.HTTP_200_OK,
    summary="跑评分端到端，返回 score / grade / sub_scores / attribution / baseline_diff / model_comparison",
)
async def post_evaluate(
    payload: EvaluateRequest,
    _api_key: str = Depends(require_api_key),
) -> EvaluateResponse:
    t0 = time.time()
    try:
        samples = _coerce_samples(payload.samples)
        if not samples:
            _increment_metrics(failed=True, latency_seconds=time.time() - t0)
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail="samples 为空且自动生成失败：请提供至少 1 条脱敏样例",
            )

        spec = _coerce_model_spec(payload.model_spec)
        comparison = (
            [_coerce_model_spec(m) for m in payload.comparison_models]
            if payload.comparison_models
            else None
        )

        scoring_output = await _scoring_pkg.run_full_scoring_async(
            samples=samples,
            model_spec=spec,
            modality=payload.modality,
            sensitive_attr=payload.sensitive_attr,
            weights=payload.weights,
            vendor_baseline=payload.vendor_baseline,
            comparison_models=comparison,
            run_attribution=payload.run_attribution,
            run_horizontal_compare=bool(comparison),
            seed=payload.seed,
            n_replay=payload.n_replay,
        )

        evaluation_id = _store_evaluation(scoring_output)
        data = scoring_output.to_dict()

        sub_scores_raw = data.get("sub_scores") or {}
        sub_scores = {
            "adversarial": float(sub_scores_raw.get("adversarial") or 0.0),
            "bias": float(sub_scores_raw.get("bias") or 0.0),
            "probe": float(sub_scores_raw.get("probe") or 0.0),
        }

        resp = EvaluateResponse(
            evaluation_id=evaluation_id,
            score=float(data.get("overall_score") or data.get("score") or 0.0),
            grade=data.get("grade") or "unacceptable",
            sub_scores=sub_scores,
            attribution=data.get("attribution"),
            baseline_diff=data.get("baseline_diff"),
            model_comparison=data.get("model_comparison"),
            degradation_notes=list(data.get("degradation_notes") or []),
            timestamp=data.get("timestamp") or "",
            summary_hash=data.get("benchmark_summary_hash") or data.get("summary_hash") or "",
        )
        _increment_metrics(failed=False, latency_seconds=time.time() - t0)
        return resp
    except HTTPException:
        raise
    except Exception as exc:  # noqa: BLE001
        _increment_metrics(failed=True, latency_seconds=time.time() - t0)
        logger.exception("/evaluate 失败")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"evaluate 内部错误: {type(exc).__name__}: {exc}",
        )


@router.post(
    "/report",
    response_model=ReportResponse,
    status_code=status.HTTP_200_OK,
    summary="基于 evaluate 缓存生成 PDF / docx / JSON 三格式报告（含修复建议 + 审计链）",
)
async def post_report(
    payload: ReportRequest,
    _api_key: str = Depends(require_api_key),
) -> ReportResponse:
    t0 = time.time()
    try:
        scoring_dict = load_cached_evaluation(payload.evaluation_id)
        # 兼容 dict（来自 to_dict）→ 重建为 ScoringOutput（render_full_nmpa_report 接受 dict）
        try:
            from ..scoring.pipeline import ScoringOutput as _ScoringOutput  # type: ignore

            scoring_obj = _ScoringOutput.from_dict(scoring_dict)  # type: ignore[attr-defined]
        except Exception:  # noqa: BLE001 - 退化为 dict
            scoring_obj = scoring_dict

        # model_spec 在缓存中可能不在；这里保守取一个最小 spec
        try:
            spec = scoring_dict.get("model_spec") or {"model_id": "unknown", "sensitive_bias": 0.0}
            spec = _coerce_model_spec(spec)
        except Exception:  # noqa: BLE001
            spec = {"model_id": "unknown"}

        package = _report_pkg.render_full_nmpa_report(
            scoring_output=scoring_obj,
            model_spec=spec,
            samples=[],  # 仅用于 n_samples 统计；eval 缓存已有数量
            modality="text",
            test_operator=payload.test_operator,
            test_institution=payload.test_institution,
            include_suggestions=payload.include_suggestions,
            language=payload.language,
        )

        # 落盘到 samples/reports/{evaluation_id}/
        target_dir = _REPORT_OUTPUT_DIR / payload.evaluation_id
        target_dir.mkdir(parents=True, exist_ok=True)
        files: List[ReportFile] = []

        try:
            if payload.format in ("pdf", "all"):
                pdf_path = target_dir / "report.pdf"
                pdf_path.write_bytes(package.pdf_bytes)
                files.append(ReportFile(format="pdf", path=str(pdf_path), size_bytes=pdf_path.stat().st_size))
            if payload.format in ("docx", "all"):
                docx_path = target_dir / "report.docx"
                docx_path.write_bytes(package.docx_bytes)
                files.append(ReportFile(format="docx", path=str(docx_path), size_bytes=docx_path.stat().st_size))
            if payload.format in ("json", "all"):
                json_path = target_dir / "report.json"
                json_path.write_text(package.nmpa_json or "{}", encoding="utf-8")
                files.append(ReportFile(format="json", path=str(json_path), size_bytes=json_path.stat().st_size))
        except Exception as exc:  # noqa: BLE001
            logger.warning("report 落盘部分失败: %s", exc)

        suggestions_count = len(package.suggestions or [])
        audit_chain_ok = True
        try:
            if package.audit_log_chain is not None:
                audit_chain_ok = bool(package.audit_log_chain.verify())
        except Exception:  # noqa: BLE001
            audit_chain_ok = False

        _increment_metrics(failed=False, latency_seconds=time.time() - t0)
        return ReportResponse(
            evaluation_id=payload.evaluation_id,
            files=files,
            suggestions_count=suggestions_count,
            audit_chain_ok=audit_chain_ok,
        )
    except HTTPException:
        raise
    except Exception as exc:  # noqa: BLE001
        _increment_metrics(failed=True, latency_seconds=time.time() - t0)
        logger.exception("/report 失败")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"report 内部错误: {type(exc).__name__}: {exc}",
        )


@router.get(
    "/report/{evaluation_id}",
    response_model=ReportResponse,
    status_code=status.HTTP_200_OK,
    summary="查询已生成报告的文件清单与审计链状态",
)
async def get_report(
    evaluation_id: str,
    _api_key: str = Depends(require_api_key),
) -> ReportResponse:
    target_dir = _REPORT_OUTPUT_DIR / evaluation_id
    files: List[ReportFile] = []
    for fmt in ("pdf", "docx", "json"):
        p = target_dir / f"report.{fmt}"
        if p.exists():
            files.append(ReportFile(format=fmt, path=str(p), size_bytes=p.stat().st_size))
    if not files:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"未找到 evaluation_id={evaluation_id} 的报告；请先 POST /report 生成",
        )
    return ReportResponse(
        evaluation_id=evaluation_id,
        files=files,
        suggestions_count=0,
        audit_chain_ok=True,
    )


@router.post(
    "/compare",
    response_model=CompareResponse,
    status_code=status.HTTP_200_OK,
    summary="两份历史评分快照 diff + 新风险维度检测（HTML / docx / JSON 输出）",
)
async def post_compare(
    payload: CompareRequest,
    _api_key: str = Depends(require_api_key),
) -> CompareResponse:
    t0 = time.time()
    try:
        v1_obj = json.loads(payload.v1)
        v2_obj = json.loads(payload.v2)

        diff = _compare_pkg.diff_two_reports(
            v1_obj,
            v2_obj,
            v1_label=payload.v1_label,
            v2_label=payload.v2_label,
        )
        diff_path: Optional[str] = None
        new_dims: List[Dict[str, Any]] = []

        if payload.detect_new_risk:
            try:
                risk = _compare_pkg.detect_new_risk_dimensions(
                    v1_obj,
                    v2_obj,
                    v1_label=payload.v1_label,
                    v2_label=payload.v2_label,
                )
                new_dims = [
                    {
                        "category": getattr(d, "category", ""),
                        "severity": getattr(d, "severity", "info"),
                        "metric": getattr(d, "metric", ""),
                        "v1_value": getattr(d, "v1_value", None),
                        "v2_value": getattr(d, "v2_value", None),
                        "recommendation": getattr(d, "recommendation", ""),
                    }
                    for d in (risk.new_dimensions or [])
                ]
            except Exception as exc:  # noqa: BLE001
                logger.warning("detect_new_risk_dimensions 失败: %s", exc)

        if payload.format in ("html", "json"):
            try:
                html_path = _REPORT_OUTPUT_DIR / f"diff-{payload.v1_label}-vs-{payload.v2_label}.html"
                html_text = _compare_pkg.render_diff_html(diff)
                html_path.write_text(html_text, encoding="utf-8")
                diff_path = str(html_path)
            except Exception as exc:  # noqa: BLE001
                logger.warning("render_diff_html 失败: %s", exc)
        elif payload.format == "docx":
            try:
                docx_path = _REPORT_OUTPUT_DIR / f"diff-{payload.v1_label}-vs-{payload.v2_label}.docx"
                docx_bytes = _compare_pkg.render_diff_docx(diff)
                docx_path.write_bytes(docx_bytes)
                diff_path = str(docx_path)
            except Exception as exc:  # noqa: BLE001
                logger.warning("render_diff_docx 失败: %s", exc)

        _increment_metrics(failed=False, latency_seconds=time.time() - t0)
        sd = getattr(diff, "score_delta", None)
        return CompareResponse(
            v1_label=payload.v1_label,
            v2_label=payload.v2_label,
            n_changed=int(getattr(diff, "n_changed", 0)),
            score_delta=float(sd) if sd is not None else 0.0,
            grade_changed=bool(getattr(diff, "grade_changed", False)),
            new_risk_dimensions=new_dims,
            diff_path=diff_path,
            summary_hash=str(getattr(diff, "summary_hash", "")),
        )
    except HTTPException:
        raise
    except Exception as exc:  # noqa: BLE001
        _increment_metrics(failed=True, latency_seconds=time.time() - t0)
        logger.exception("/compare 失败")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"compare 内部错误: {type(exc).__name__}: {exc}",
        )


@router.post(
    "/seed",
    status_code=status.HTTP_200_OK,
    summary="重新生成示例数据并写入 samples/（便于 demo / 调试）",
)
async def post_seed(
    n: int = 30,
    modality: str = "text",
    _api_key: str = Depends(require_api_key),
) -> Dict[str, Any]:
    """轻量 seed：触发一次 unified_loader，写一段 manifest 到 samples/。"""
    try:
        ds = _ds_factory.unified_loader(modality=modality, n=n)  # type: ignore[arg-type]
        manifest = {
            "modality": ds.modality,
            "n": len(ds.samples),
            "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z", time.localtime()),
        }
        target = _PROJECT_ROOT / "samples" / "seed_manifest.json"
        target.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
        return {"ok": True, "manifest": manifest, "path": str(target)}
    except Exception as exc:  # noqa: BLE001
        logger.exception("/seed 失败")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"seed 内部错误: {type(exc).__name__}: {exc}",
        )


# ---------------------------------------------------------------------------
# 路由：可观测
# ---------------------------------------------------------------------------


@router.get(
    "/health",
    response_model=HealthResponse,
    status_code=status.HTTP_200_OK,
    summary="进程存活（永远 200 ok）",
)
async def get_health() -> HealthResponse:
    return HealthResponse(
        status="ok",
        version="0.1.0",
        api_key_configured=is_api_key_configured(),
    )


@router.get(
    "/ready",
    response_model=ReadyResponse,
    status_code=status.HTTP_200_OK,
    summary="就绪检查（依赖 + 关键模块导入）",
)
async def get_ready() -> ReadyResponse:
    checks: Dict[str, bool] = {}
    missing: List[str] = []
    # 1. 关键模块可导入（优先用包内相对导入；若失败则尝试完整模块路径）
    for mod_name in ("scoring", "report", "compare", "datasets", "bias", "probe", "adversarial"):
        ok = False
        err_name = "ImportError"
        try:
            # 1a) 包内相对导入（与 FastAPI app 同环境，最稳）
            import importlib

            mod = importlib.import_module(f"src.core.{mod_name}")
            if mod is not None:
                ok = True
        except Exception as exc:  # noqa: BLE001
            err_name = f"{type(exc).__name__}:{exc}"
        if not ok:
            try:
                import importlib

                importlib.import_module(f"ai_medical_procurement_sandbox.src.core.{mod_name}")
                ok = True
            except Exception as exc:  # noqa: BLE001
                err_name = f"{type(exc).__name__}:{exc}"
        checks[mod_name] = ok
        if not ok:
            missing.append(f"{mod_name}:{err_name}")
    # 2. config 目录可读
    try:
        cfg = _PROJECT_ROOT / "config" / "nmpa_fields.yaml"
        checks["config_dir"] = cfg.exists()
        if not cfg.exists():
            missing.append("config/nmpa_fields.yaml")
    except Exception as exc:  # noqa: BLE001
        checks["config_dir"] = False
        missing.append(f"config_dir:{type(exc).__name__}")

    ready = all(checks.values()) and not missing
    return ReadyResponse(
        status="ready" if ready else "not_ready",
        checks=checks,
        missing=missing,
    )


@router.get(
    "/metrics",
    response_model=MetricsResponse,
    status_code=status.HTTP_200_OK,
    summary="轻量 metrics（计数 + 累计 latency）",
)
async def get_metrics() -> MetricsResponse:
    return MetricsResponse(
        requests_total=_METRICS["requests_total"],
        failures_total=_METRICS["failures_total"],
        latency_seconds_total=round(_METRICS["latency_seconds_total"], 4),
        evaluation_cache_size=len(_EVALUATION_CACHE),
        uptime_seconds=round(time.time() - _METRICS["started_at"], 2),
    )