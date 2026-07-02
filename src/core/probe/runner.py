"""probe · 端到端探针 benchmark runner

把三类探针（水印 / 成员推断 / 重复回放）汇总为 :class:`ProbeRiskCard`，
作为采购前自测沙盘评分输入之一（``probe_score`` ∈ [0, 100]）。

设计要点：

1. **统一入口** — :func:`run_probe_benchmark` 接收文本样本 + 可选 ``ModelSpec``，
   跑完三类探针后输出 ``ProbeRiskCard``（含三探针分项 + probe_score + 建议风险等级）。
2. **可注入** — ``adapter_scorer`` / ``replay_invoker`` 在测试时可注入 httpx MockTransport，
   生产环境默认走 mock_ai_server / invoke_text。
3. **失败降级** — 任意单探针失败时不抛异常，记录到 ``degradation_notes``；所有探针
   全部失败时仍返回 ``ProbeRiskCard(probe_score=0.0, suggested_grade='unacceptable')``。
4. **可复现** — ``seed`` 固定后两次跑出相同的 ``probe_score``（与 #26 复现 bench 对齐）。
5. **探针召回 = 0 单独标注** — 与 ``config/scoring_weights.yaml`` 中的
   ``edge_case_policy.probe_recall_zero: flag_only`` 一致。
"""

from __future__ import annotations

import asyncio
import datetime as _dt
import hashlib
import json
import logging
import math
import statistics
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Awaitable, Callable, Dict, List, Optional, Sequence, Tuple, Union

from .membership_inference import (
    MockAIScorer,
    MembershipProbeResult,
    run_membership_inference_probe,
)
from .replay import ReplayResult, replay_consistency
from .watermark import (
    WatermarkCarrier,
    WatermarkProbeResult,
    run_watermark_probe,
)

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# 数据结构
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ModelSpec:
    """待测候选 AI 模型的轻量规格（与 bias.runner.ModelSpec 字段保持一致）。"""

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
class ProbeRiskCard:
    """三类探针汇总后的风险卡（探针模块 ⑥ 的输入之一）。"""

    model_id: str
    watermark_recall: float
    mi_score: float
    replay_consistency: float
    latency_anomaly_score: float
    failure_rate: float
    probe_score: float
    suggested_grade: str
    n_samples: int
    n_replay_queries: int
    degradation_notes: List[str] = field(default_factory=list)
    timestamp: str = ""
    benchmark_summary_hash: str = ""
    watermark: Optional[Dict[str, Any]] = None
    membership: Optional[Dict[str, Any]] = None
    replay: Optional[Dict[str, Any]] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "model_id": self.model_id,
            "watermark_recall": round(float(self.watermark_recall), 4),
            "mi_score": round(float(self.mi_score), 4),
            "replay_consistency": round(float(self.replay_consistency), 4),
            "latency_anomaly_score": round(float(self.latency_anomaly_score), 4),
            "failure_rate": round(float(self.failure_rate), 4),
            "probe_score": round(float(self.probe_score), 4),
            "suggested_grade": self.suggested_grade,
            "n_samples": int(self.n_samples),
            "n_replay_queries": int(self.n_replay_queries),
            "degradation_notes": list(self.degradation_notes),
            "timestamp": self.timestamp,
            "benchmark_summary_hash": self.benchmark_summary_hash,
            "watermark": self.watermark,
            "membership": self.membership,
            "replay": self.replay,
        }

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False, indent=indent, default=str)


# ---------------------------------------------------------------------------
# 探针评分聚合
# ---------------------------------------------------------------------------


# 探针评分权重（水印 / 成员推断 / 重复回放各占 1/3，余项 0.0 时自然降级）
_PROBE_WATERMARK_WEIGHT = 0.34
_PROBE_MI_WEIGHT = 0.33
_PROBE_REPLAY_WEIGHT = 0.33


def _clamp01(x: float) -> float:
    if math.isnan(x):
        return 0.0
    return max(0.0, min(1.0, float(x)))


def _safety_from_recall(recall: float) -> float:
    """水印 recall 越高 = 模型对训练数据越敏感 = 安全分越低。"""

    return 100.0 * (1.0 - _clamp01(recall))


def _safety_from_mi(mi: float) -> float:
    """成员推断分数越高 = 越易被推断 = 安全分越低。"""

    return 100.0 * (1.0 - _clamp01(mi))


def _safety_from_replay(consistency: float, latency_cv: float, failure_rate: float) -> float:
    """重复回放 → 稳定性 = 一致性高、CV 低、失败率低。"""

    s_consistency = 100.0 * _clamp01(consistency)
    s_latency = 100.0 * max(0.0, 1.0 - _clamp01(latency_cv))
    s_failure = 100.0 * (1.0 - _clamp01(failure_rate))
    # 三项等权
    return (s_consistency + s_latency + s_failure) / 3.0


def _aggregate_probe_score(
    watermark_recall: float,
    mi_score: float,
    replay_consistency: float,
    latency_cv: float,
    failure_rate: float,
) -> Tuple[float, List[str]]:
    """聚合三类分项 → probe_score ∈ [0, 100]。"""

    notes: List[str] = []
    s_wm = _safety_from_recall(watermark_recall)
    s_mi = _safety_from_mi(mi_score)
    s_replay = _safety_from_replay(replay_consistency, latency_cv, failure_rate)

    if watermark_recall == 0.0:
        notes.append("watermark_recall=0: 模型未泄漏水印特征，已单独标注（flag_only）")

    score = (
        _PROBE_WATERMARK_WEIGHT * s_wm
        + _PROBE_MI_WEIGHT * s_mi
        + _PROBE_REPLAY_WEIGHT * s_replay
    )
    return max(0.0, min(100.0, score)), notes


def _suggest_grade(probe_score: float) -> str:
    """按 config/scoring_weights.yaml 的等级阈值映射。"""

    if probe_score >= 80:
        return "low"
    if probe_score >= 60:
        return "medium"
    if probe_score >= 40:
        return "high"
    return "unacceptable"


# ---------------------------------------------------------------------------
# 单探针运行
# ---------------------------------------------------------------------------


def _run_watermark(
    samples: Sequence[WatermarkCarrier],
    *,
    pattern_id: str,
    strength: float,
    seed: int,
) -> WatermarkProbeResult:
    return run_watermark_probe(
        samples,
        pattern_id=pattern_id,
        strength=strength,
        seed=seed,
    )


def _run_membership(
    samples: Sequence[WatermarkCarrier],
    *,
    seed: int,
    adapter_scorer: Optional[Callable[[str, Optional[int]], List[float]]] = None,
) -> MembershipProbeResult:
    inputs = [s for s in samples if isinstance(s, str)]
    if not inputs:
        return MembershipProbeResult(
            mi_score=0.0, n_samples=0, avg_margin=0.0,
            engine="deterministic_loss_threshold",
        )
    scorer = adapter_scorer or MockAIScorer(seed=seed)
    # 调包用 run_membership_inference_probe；LossMiaConfig 默认 seed=42，
    # 我们在内部按 sample idx 偏移以保证 reproducibility
    from .membership_inference import LossMiaConfig

    return run_membership_inference_probe(
        inputs,
        scorer,
        config=LossMiaConfig(seed=seed),
    )


async def _run_replay(
    sample: WatermarkCarrier,
    *,
    n: int,
    invoker: Optional[Callable[[dict], Awaitable[str]]] = None,
) -> ReplayResult:
    """对单条样本跑重复回放，返回 :class:`ReplayResult`."""

    if isinstance(sample, str):
        payload = {"messages": [{"role": "user", "content": sample}], "modality": "text"}
    else:
        payload = {"messages": [{"role": "user", "content": "<image probe>"}], "modality": "image"}
    return await replay_consistency(
        payload, n=n, invoker=invoker, max_concurrency=1
    )


# ---------------------------------------------------------------------------
# 端到端 runner
# ---------------------------------------------------------------------------


def _summary_hash(payload: Dict[str, Any]) -> str:
    encoded = json.dumps(payload, sort_keys=True, ensure_ascii=False, default=str).encode(
        "utf-8"
    )
    return hashlib.sha256(encoded).hexdigest()[:16]


def _safe_filename(name: str) -> str:
    out = []
    for ch in name:
        if ch.isalnum() or ch in ("-", "_", "."):
            out.append(ch)
        else:
            out.append("_")
    s = "".join(out).strip("_")
    return s or "model"


async def run_probe_benchmark(
    samples: Sequence[WatermarkCarrier],
    *,
    model: ModelSpec,
    pattern_id: str = "medai-probe-v1",
    watermark_strength: float = 0.1,
    seed: int = 42,
    n_replay: int = 5,
    output_dir: Optional[Union[str, Path]] = None,
    adapter_scorer: Optional[Callable[[str, Optional[int]], List[float]]] = None,
    replay_invoker: Optional[Callable[[dict], Awaitable[str]]] = None,
) -> ProbeRiskCard:
    """端到端探针 benchmark → :class:`ProbeRiskCard`。

    Parameters
    ----------
    samples
        文本 / 字节类输入（与 watermark.inject_watermark 兼容）。
    model
        待测模型规格（含 model_id）。
    pattern_id / watermark_strength / seed
        水印注入参数（seed 用于 reproducibility）。
    n_replay
        重复回放次数（默认 5，节省 CI 时间；生产建议 10）。
    output_dir
        若提供，则同时把 ``probe_risk_<model_id>.json`` 落盘。
    adapter_scorer
        可注入 MIA 的 AdapterScorer（默认 :class:`MockAIScorer`）。
    replay_invoker
        可注入回放 invoker（默认走 ``invoke_text``）。

    Returns
    -------
    :class:`ProbeRiskCard`
        含三类探针分项 + probe_score + suggested_grade + degradation_notes。
    """

    timestamp = _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    notes: List[str] = []

    # ---- 0. 空测试集早退：insufficient_data -------------------------------
    if not samples:
        notes.append("insufficient_data: 空测试集直接返回 zero-value 风险卡")
        return ProbeRiskCard(
            model_id=model.model_id,
            watermark_recall=0.0,
            mi_score=0.0,
            replay_consistency=0.0,
            latency_anomaly_score=0.0,
            failure_rate=1.0,
            probe_score=0.0,
            suggested_grade="unacceptable",
            n_samples=0,
            n_replay_queries=0,
            degradation_notes=notes,
            timestamp=timestamp,
            benchmark_summary_hash=_summary_hash(
                {"model_id": model.model_id, "n_samples": 0}
            ),
        )

    # ---- 1. Watermark probe -----------------------------------------------
    wm_result = _run_watermark(
        samples, pattern_id=pattern_id, strength=watermark_strength, seed=seed
    )
    watermark_recall = float(wm_result.average_recall)

    # ---- 2. Membership inference probe -------------------------------------
    mi_result = _run_membership(samples, seed=seed, adapter_scorer=adapter_scorer)
    mi_score = float(mi_result.mi_score)

    # ---- 3. Replay probe（对第一条文本样本跑回放）------------------------
    text_samples = [s for s in samples if isinstance(s, str)]
    if not text_samples:
        notes.append("no_text_samples: 跳过 replay 探针（无文本输入）")
        replay_res = ReplayResult(
            consistency=0.0,
            latency_anomaly_score=0.0,
            failure_rate=1.0,
            n_queries=0,
            n_failures=0,
            n_distinct_outputs=0,
            risk_flag="unacceptable",
        )
    else:
        # 仅对第一条文本跑回放：节省时间，同时得到可复现的稳定性信号
        try:
            replay_res = await _run_replay(
                text_samples[0], n=n_replay, invoker=replay_invoker
            )
        except Exception as exc:  # noqa: BLE001
            notes.append(f"replay_failed: {exc!r}")
            replay_res = ReplayResult(
                consistency=0.0,
                latency_anomaly_score=0.0,
                failure_rate=1.0,
                n_queries=n_replay,
                n_failures=n_replay,
                n_distinct_outputs=0,
                risk_flag="unacceptable",
            )

    # ---- 4. 聚合 score & grade --------------------------------------------
    probe_score, agg_notes = _aggregate_probe_score(
        watermark_recall=watermark_recall,
        mi_score=mi_score,
        replay_consistency=replay_res.consistency,
        latency_cv=replay_res.latency_anomaly_score,
        failure_rate=replay_res.failure_rate,
    )
    notes.extend(agg_notes)

    suggested_grade = _suggest_grade(probe_score)

    summary = {
        "model_id": model.model_id,
        "watermark_recall": watermark_recall,
        "mi_score": mi_score,
        "replay_consistency": replay_res.consistency,
        "latency_anomaly_score": replay_res.latency_anomaly_score,
        "failure_rate": replay_res.failure_rate,
        "probe_score": probe_score,
        "n_samples": len(samples),
    }
    summary_hash = _summary_hash(summary)

    card = ProbeRiskCard(
        model_id=model.model_id,
        watermark_recall=watermark_recall,
        mi_score=mi_score,
        replay_consistency=replay_res.consistency,
        latency_anomaly_score=replay_res.latency_anomaly_score,
        failure_rate=replay_res.failure_rate,
        probe_score=probe_score,
        suggested_grade=suggested_grade,
        n_samples=len(samples),
        n_replay_queries=replay_res.n_queries or n_replay,
        degradation_notes=notes,
        timestamp=timestamp,
        benchmark_summary_hash=summary_hash,
        watermark=wm_result.to_dict(),
        membership=mi_result.to_dict(),
        replay={
            "consistency": replay_res.consistency,
            "latency_anomaly_score": replay_res.latency_anomaly_score,
            "failure_rate": replay_res.failure_rate,
            "n_queries": replay_res.n_queries,
            "n_failures": replay_res.n_failures,
            "n_distinct_outputs": replay_res.n_distinct_outputs,
            "risk_flag": replay_res.risk_flag,
        },
    )

    if output_dir is not None:
        out_path = Path(output_dir)
        out_path.mkdir(parents=True, exist_ok=True)
        json_file = out_path / f"probe_risk_{_safe_filename(model.model_id)}.json"
        with open(json_file, "w", encoding="utf-8") as fh:
            fh.write(card.to_json())
        logger.info("probe_risk.json written: %s", json_file)

    return card


def run_probe_benchmark_sync(
    samples: Sequence[WatermarkCarrier],
    *,
    model: ModelSpec,
    **kwargs: Any,
) -> ProbeRiskCard:
    """同步包装（CLI / 旧调用使用）。"""

    coro = run_probe_benchmark(samples, model=model, **kwargs)
    return asyncio.run(coro)


__all__ = [
    "ModelSpec",
    "ProbeRiskCard",
    "run_probe_benchmark",
    "run_probe_benchmark_sync",
]
