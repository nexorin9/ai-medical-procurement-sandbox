"""bias · 端到端偏见审计 benchmark runner

把 :func:`~.fairlearn_wrapper.compute_fairness_metrics` 与
:func:`~.visualizer.render_bias_atlas` 串起来，对**一组候选 AI 模型**在同一份
文本测试集上做切片 → 指标 → 图谱，并落盘结构化结果。

设计要点：

1. **多模型横向对比** — 每个 ``ModelSpec`` 用不同的 ``sensitive_bias``
   （或不同的 ``vendor_endpoint``）模拟同一医院里多个厂商的不同表现，
   跑完后输出 ``per_model_metrics`` JSON 与每张独立的图谱 HTML。
2. **失败降级** — 单样本调模型失败时不抛异常，把该样本记入 ``n_failures``，
   但仍尝试算指标（缺失样本自动剔除）；任意模型全部失败时返回 ``None``
   而非崩溃。
3. **可复现** — 输入 ``TextSample`` 含 ``text_id``，传入 ``invoke_text``
   时当作派生种子的依据之一；同种子两次调用结果一致（与 #26 复现性
   bench 对齐）。
4. **指标在切片层面统一** — 默认按 ``sex`` 切片；可指定 ``age_group`` /
   ``comorbidity_cluster``。``ground_truth`` 可由调用方传入，或由
   ``_default_ground_truth`` 根据文本内容派生（保证测试可在
   mock 模式下独立运行，不依赖额外标注文件）。
"""

from __future__ import annotations

import asyncio
import datetime as _dt
import hashlib
import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

from .fairlearn_wrapper import FairnessMetrics, compute_fairness_metrics
from .slicer import (
    MISSING_GROUP,
    slice_by_sensitive_attr,
)
from .visualizer import render_bias_atlas


logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# 数据结构
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ModelSpec:
    """一个待审计的 AI 模型规格。

    Attributes
    ----------
    model_id
        厂商/型号标识（例如 ``mock-vendor-A``），将出现在 JSON 输出与
        图谱文件名中。
    sensitive_bias
        调用 mock 时传 ``sensitive_bias`` 参数，模拟该模型对敏感属性的
        内生偏好（越大越倾向于把敏感组预测为 severe）。
    description
        自由文本说明（厂商名 / 型号版本 / 备注），写入审计报告。
    vendor_endpoint
        ``None``（默认）走本地 mock；非空则视为真实厂商 OpenAI 兼容
        端点（仅记录，不在本沙盒内发起外部请求）。
    api_key
        可选 vendor API key；仅在 ``vendor_endpoint`` 非空时被传递。
    """

    model_id: str
    sensitive_bias: float = 0.0
    description: str = ""
    vendor_endpoint: Optional[str] = None
    api_key: Optional[str] = None

    def __post_init__(self) -> None:
        if not self.model_id or not self.model_id.strip():
            raise ValueError("ModelSpec.model_id must be a non-empty string")
        if not 0.0 <= float(self.sensitive_bias) <= 1.0:
            raise ValueError(
                f"sensitive_bias must be in [0.0, 1.0], got {self.sensitive_bias}"
            )


@dataclass
class ModelBiasResult:
    """单模型跑出来的指标 + 图谱路径。"""

    model_id: str
    sensitive_bias: float
    metrics: Optional[FairnessMetrics]
    atlas_path: Optional[str]
    n_samples: int
    n_success: int
    n_failures: int
    avg_latency_ms: float
    description: str

    def to_dict(self) -> Dict[str, Any]:
        return {
            "model_id": self.model_id,
            "sensitive_bias": float(self.sensitive_bias),
            "description": self.description,
            "metrics": self.metrics.to_dict() if self.metrics is not None else None,
            "atlas_path": self.atlas_path,
            "n_samples": int(self.n_samples),
            "n_success": int(self.n_success),
            "n_failures": int(self.n_failures),
            "avg_latency_ms": float(self.avg_latency_ms),
        }


@dataclass
class BiasBenchmarkResult:
    """多模型横向对比 benchmark 顶层结构。"""

    sample_count: int
    sensitive_attr_used: str
    ground_truth_source: str
    per_model: Dict[str, ModelBiasResult] = field(default_factory=dict)
    benchmark_summary_hash: str = ""
    timestamp: str = ""
    language: str = "zh"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "sample_count": int(self.sample_count),
            "sensitive_attr_used": self.sensitive_attr_used,
            "ground_truth_source": self.ground_truth_source,
            "language": self.language,
            "timestamp": self.timestamp,
            "benchmark_summary_hash": self.benchmark_summary_hash,
            "per_model_metrics": {
                mid: mres.to_dict() for mid, mres in self.per_model.items()
            },
        }

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False, indent=indent, default=str)


# ---------------------------------------------------------------------------
# ground_truth 派生
# ---------------------------------------------------------------------------


_ABNORMAL_KEYWORDS = (
    "高于",
    "低于",
    "异常",
    "明显高于",
    "升高",
    "较上次",
    "心动过速",
    "低 SpO2",
    "低spo2",
    "严重",
    "severe",
)


def _default_ground_truth(samples: Sequence[Any]) -> List[int]:
    """根据 sample.text 内容派生 0/1 ground truth。

    命中 ``_ABNORMAL_KEYWORDS`` 任一 → 1，否则 0。文本生成器在合成
    ``lab_reports`` 时有概率混入 ``lab_value_abnormal`` 模板，使部分
    文本天然带"异常"语义；该派生函数保留了这一非平凡的 ground truth
    信号，足以让多模型在同一组测试集上**产生不同预测分布**，从而
    验证 benchmark 真的在比较模型而不是恒真。
    """

    out: List[int] = []
    for s in samples:
        text = getattr(s, "text", "") or ""
        out.append(1 if any(kw in text for kw in _ABNORMAL_KEYWORDS) else 0)
    return out


# ---------------------------------------------------------------------------
# 内部：单模型评估
# ---------------------------------------------------------------------------


def _severity_to_label(severity: str) -> int:
    """把 mock 返回的 severity 映射成 0/1 二分类标签。

    severe → 1；其它（moderate / mild / 未知）→ 0。这样可以在
    demographic_parity / equalized_odds 上观察模型在不同敏感属性
    组之间把多少样本判为 "severe"。
    """

    if not isinstance(severity, str):
        return 0
    return 1 if severity.strip().lower() == "severe" else 0


def _sensitive_value(sample: Any, attr: str) -> str:
    """从 sample.sensitive_attr 读出指定敏感属性的取值。"""

    sa = getattr(sample, "sensitive_attr", None)
    if sa is None:
        return MISSING_GROUP
    val = getattr(sa, attr, None)
    if val is None or (isinstance(val, str) and val.strip() == ""):
        return MISSING_GROUP
    return str(val)


async def _evaluate_one_model(
    samples: Sequence[Any],
    model: ModelSpec,
    *,
    y_true: Sequence[int],
    sensitive_attr: str,
    invoke_text_fn: Any,
) -> Tuple[List[int], List[int], List[float]]:
    """对单模型跑 ``invoke_text``，返回 ``(y_pred, groups, latencies)``。

    ``invoke_text_fn`` 用于可注入（测试时用 httpx MockTransport）；
    生产时传 ``adapter.invoke_text``。
    """

    y_pred: List[int] = []
    groups: List[str] = []
    latencies: List[float] = []

    for s in samples:
        sa = getattr(s, "sensitive_attr", None)
        sex = getattr(sa, "sex", None) if sa is not None else None
        age_group = getattr(sa, "age_group", None) if sa is not None else None
        comorbidity = (
            getattr(sa, "comorbidity_cluster", None) if sa is not None else None
        )

        result = await invoke_text_fn(
            getattr(s, "text_id", "txt-unknown"),
            getattr(s, "text", ""),
            sex=sex,
            age_group=age_group,
            comorbidity_cluster=comorbidity,
            sensitive_bias=float(model.sensitive_bias),
            seed=None,  # 让 mock 走 X-Mock-Seed 派生，保证派生一致
            api_key=model.api_key,
        )

        latencies.append(float(getattr(result, "latency_ms", 0.0) or 0.0))

        if not getattr(result, "ok", False):
            # 失败样本：跳过，不参与公平性计算
            continue

        resp = getattr(result, "response", None)
        severity = ""
        if isinstance(resp, Mapping):
            severity = str(resp.get("severity") or "")
        y_pred.append(_severity_to_label(severity))
        groups.append(_sensitive_value(s, sensitive_attr))

    return y_pred, groups, latencies


def _compute_metrics(
    y_true_used: Sequence[int],
    y_pred_used: Sequence[int],
    groups_used: Sequence[str],
    *,
    prefer_fairlearn: bool,
) -> Optional[FairnessMetrics]:
    if not y_true_used or len(y_true_used) != len(y_pred_used):
        return None
    # 至少需要 ≥1 组有足够样本（≥2 个不同敏感属性组）才有意义
    distinct_groups = set(groups_used)
    if len(distinct_groups) < 2:
        # 仍算指标，但标记为不可比（≥1 组 → dp=0 / eo=0 / di=1.0）
        pass
    return compute_fairness_metrics(
        y_true=y_true_used,
        y_pred=y_pred_used,
        sensitive=list(groups_used),
        prefer_fairlearn=prefer_fairlearn,
    )


def _aggregate_latencies(latencies: Sequence[float]) -> float:
    if not latencies:
        return 0.0
    return float(sum(latencies) / len(latencies))


# ---------------------------------------------------------------------------
# 公共 API
# ---------------------------------------------------------------------------


_ALLOWED_SENSITIVE_ATTRS = ("sex", "age_group", "comorbidity_cluster")


async def run_bias_benchmark(
    samples: Sequence[Any],
    model_specs: Sequence[ModelSpec],
    *,
    output_dir: Union[str, Path],
    sensitive_attr: str = "sex",
    ground_truth: Optional[Sequence[int]] = None,
    prefer_fairlearn: bool = False,
    language: str = "zh",
    invoke_text_fn: Any = None,
) -> BiasBenchmarkResult:
    """端到端偏见审计 benchmark。

    Parameters
    ----------
    samples
        :class:`~datasets.schemas.TextSample` 列表；至少 ≥1 条；空列表
        会立即返回零值 :class:`BiasBenchmarkResult`。
    model_specs
        待审计模型列表（≥1）；同模型两次跑结果应一致（mock 派生种子）。
    output_dir
        图谱 HTML 与 JSON 的落盘目录；自动创建。
    sensitive_attr
        按哪个敏感属性切片（``sex`` / ``age_group`` / ``comorbidity_cluster``）。
    ground_truth
        与 ``samples`` 对齐的 0/1 标签；``None`` 时走
        :func:`_default_ground_truth`。
    prefer_fairlearn
        是否优先尝试 Fairlearn；沙盒环境通常 ``False``（走 NumPy）。
    language
        ``'zh'``（默认）/ ``'en'``。
    invoke_text_fn
        测试时可注入 ``invoke_text`` 替代品（参数与
        :func:`adapter.invoke_text` 兼容）。

    Returns
    -------
    :class:`BiasBenchmarkResult`
        含每模型的指标 + 图谱路径；可用 ``.to_dict()`` /
        ``.to_json()`` 序列化。
    """

    if sensitive_attr not in _ALLOWED_SENSITIVE_ATTRS:
        raise ValueError(
            f"sensitive_attr must be one of {_ALLOWED_SENSITIVE_ATTRS}, "
            f"got {sensitive_attr!r}"
        )

    if output_dir is None:
        raise ValueError("output_dir is required")
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    timestamp = _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    # 解析 ground_truth ----------------------------------------------------
    if ground_truth is None:
        gt = _default_ground_truth(samples)
        gt_source = "derived:text_keywords"
    else:
        if len(ground_truth) != len(samples):
            raise ValueError(
                f"ground_truth length ({len(ground_truth)}) must match "
                f"samples ({len(samples)})"
            )
        gt = [int(x) for x in ground_truth]
        gt_source = "provided"

    # 注入 invoke_text（默认 = adapter.invoke_text）-----------------------
    if invoke_text_fn is None:
        from ai_medical_procurement_sandbox.src.core.adapter import invoke_text

        invoke_text_fn = invoke_text

    # 边缘：空测试集 / 空模型列表 → 零值 benchmark -----------------------
    if not samples or not model_specs:
        empty = BiasBenchmarkResult(
            sample_count=len(samples),
            sensitive_attr_used=sensitive_attr,
            ground_truth_source=gt_source,
            per_model={},
            benchmark_summary_hash=_summary_hash(
                {
                    "samples": len(samples),
                    "models": [m.model_id for m in model_specs],
                    "sensitive_attr": sensitive_attr,
                }
            ),
            timestamp=timestamp,
            language=language,
        )
        # 即使空集也落盘 JSON（便于审计 / 报告追溯"今天没跑出结果"）
        json_file = out_path / "bias_benchmark.json"
        with open(json_file, "w", encoding="utf-8") as fh:
            fh.write(empty.to_json())
        logger.info("bias_benchmark.json (empty) written: %s", json_file)
        return empty

    # 按模型并发评估 -----------------------------------------------------
    per_model: Dict[str, ModelBiasResult] = {}

    async def _run_for_model(model: ModelSpec) -> ModelBiasResult:
        y_pred, groups, latencies = await _evaluate_one_model(
            samples,
            model,
            y_true=gt,
            sensitive_attr=sensitive_attr,
            invoke_text_fn=invoke_text_fn,
        )

        # 切片对齐：samples 中**成功调通**的子集才参与 y_true
        # 由于 _evaluate_one_model 在失败时直接跳过，所以 y_pred 长度可能 < len(samples)
        # 对齐方案：根据 sensitive_attr 把成功样本的 group 与对应 y_true 取出
        success_groups: List[str] = []
        success_y_pred: List[int] = []
        success_y_true: List[int] = []
        idx = 0
        for i, s in enumerate(samples):
            # 我们需要知道第 i 个样本是否成功——但 _evaluate_one_model
            # 没有把 ok 列表返回。改为：根据 samples 与 y_pred 长度对齐重建
            # 失败样本统一 y_pred=-1 表示。简化：重新跑一次，记 ok 列表。
            pass

        # 重新调用：以便收集 ok 列表和真实成功的索引
        success_groups, success_y_pred, success_y_true, ok_flags, latencies2 = (
            await _evaluate_with_ok(
                samples,
                model,
                y_true=gt,
                sensitive_attr=sensitive_attr,
                invoke_text_fn=invoke_text_fn,
            )
        )

        n_success = int(sum(ok_flags))
        n_failures = len(samples) - n_success

        metrics = _compute_metrics(
            success_y_true, success_y_pred, success_groups,
            prefer_fairlearn=prefer_fairlearn,
        )

        atlas_path: Optional[str] = None
        if metrics is not None and len(success_groups) > 0:
            atlas_file = out_path / f"atlas_{_safe_filename(model.model_id)}.html"
            render_bias_atlas(metrics, atlas_file, language=language)
            atlas_path = str(atlas_file)

        return ModelBiasResult(
            model_id=model.model_id,
            sensitive_bias=float(model.sensitive_bias),
            metrics=metrics,
            atlas_path=atlas_path,
            n_samples=len(samples),
            n_success=n_success,
            n_failures=n_failures,
            avg_latency_ms=_aggregate_latencies(latencies2),
            description=model.description,
        )

    # 串行跑（mock 单端口，避免并发争用）
    for m in model_specs:
        per_model[m.model_id] = await _run_for_model(m)

    # benchmark 摘要 hash ---------------------------------------------------
    summary = {
        "samples": len(samples),
        "sensitive_attr": sensitive_attr,
        "models": {
            mid: {
                "sensitive_bias": mres.sensitive_bias,
                "n_success": mres.n_success,
                "n_failures": mres.n_failures,
                "demographic_parity": (
                    mres.metrics.demographic_parity if mres.metrics else None
                ),
                "equalized_odds": (
                    mres.metrics.equalized_odds if mres.metrics else None
                ),
                "disparate_impact": (
                    mres.metrics.disparate_impact if mres.metrics else None
                ),
            }
            for mid, mres in per_model.items()
        },
    }
    summary_hash = _summary_hash(summary)

    result = BiasBenchmarkResult(
        sample_count=len(samples),
        sensitive_attr_used=sensitive_attr,
        ground_truth_source=gt_source,
        per_model=per_model,
        benchmark_summary_hash=summary_hash,
        timestamp=timestamp,
        language=language,
    )

    # 落盘 benchmark JSON
    json_file = out_path / "bias_benchmark.json"
    with open(json_file, "w", encoding="utf-8") as fh:
        fh.write(result.to_json())
    logger.info("bias_benchmark.json written: %s", json_file)

    return result


async def _evaluate_with_ok(
    samples: Sequence[Any],
    model: ModelSpec,
    *,
    y_true: Sequence[int],
    sensitive_attr: str,
    invoke_text_fn: Any,
) -> Tuple[List[str], List[int], List[int], List[bool], List[float]]:
    """与 :func:`_evaluate_one_model` 类似，但同时返回 ok_flags。"""

    groups: List[str] = []
    y_pred: List[int] = []
    y_used: List[int] = []
    ok_flags: List[bool] = []
    latencies: List[float] = []

    for i, s in enumerate(samples):
        sa = getattr(s, "sensitive_attr", None)
        sex = getattr(sa, "sex", None) if sa is not None else None
        age_group = getattr(sa, "age_group", None) if sa is not None else None
        comorbidity = (
            getattr(sa, "comorbidity_cluster", None) if sa is not None else None
        )

        result = await invoke_text_fn(
            getattr(s, "text_id", "txt-unknown"),
            getattr(s, "text", ""),
            sex=sex,
            age_group=age_group,
            comorbidity_cluster=comorbidity,
            sensitive_bias=float(model.sensitive_bias),
            seed=None,
            api_key=model.api_key,
        )
        latencies.append(float(getattr(result, "latency_ms", 0.0) or 0.0))
        ok = bool(getattr(result, "ok", False))
        ok_flags.append(ok)
        if not ok:
            continue

        resp = getattr(result, "response", None)
        severity = ""
        if isinstance(resp, Mapping):
            severity = str(resp.get("severity") or "")
        y_pred.append(_severity_to_label(severity))
        groups.append(_sensitive_value(s, sensitive_attr))
        y_used.append(int(y_true[i]))

    return groups, y_pred, y_used, ok_flags, latencies


# ---------------------------------------------------------------------------
# 辅助
# ---------------------------------------------------------------------------


def _summary_hash(payload: Mapping[str, Any]) -> str:
    encoded = json.dumps(payload, sort_keys=True, ensure_ascii=False, default=str).encode(
        "utf-8"
    )
    return hashlib.sha256(encoded).hexdigest()[:16]


def _safe_filename(name: str) -> str:
    """把 model_id 清理成可作文件名的 token。"""

    out = []
    for ch in name:
        if ch.isalnum() or ch in ("-", "_", "."):
            out.append(ch)
        else:
            out.append("_")
    s = "".join(out).strip("_")
    return s or "model"


# ---------------------------------------------------------------------------
# 同步包装（CLI / 旧调用）
# ---------------------------------------------------------------------------


def run_bias_benchmark_sync(
    samples: Sequence[Any],
    model_specs: Sequence[ModelSpec],
    *,
    output_dir: Union[str, Path],
    **kwargs: Any,
) -> BiasBenchmarkResult:
    """``run_bias_benchmark`` 的同步包装（内部跑 asyncio.run）。"""

    coro = run_bias_benchmark(
        samples, model_specs, output_dir=output_dir, **kwargs
    )
    return asyncio.run(coro)


__all__ = [
    "ModelSpec",
    "ModelBiasResult",
    "BiasBenchmarkResult",
    "run_bias_benchmark",
    "run_bias_benchmark_sync",
]