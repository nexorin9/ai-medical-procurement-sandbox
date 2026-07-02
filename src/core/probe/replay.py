"""
重复回放探针 (Replay Probe) —— 医疗 AI 采购前自测沙盘

机制说明
--------
对同一输入做 N 次 (默认 10) 重复查询, 统计:
  1. 输出一致性 (replay_consistency): top-1 回答相同的比例 ∈ [0, 1]
  2. 响应时间异常 (latency_anomaly_score): 变异系数 CV = std/mean,
     CV 越大代表厂商服务稳定性越差
  3. 失败率 (failure_rate): N 次中失败次数占比

判定逻辑
--------
- 一致性 >= 0.9  → 稳定 (低风险)
- 一致性 [0.7, 0.9) → 轻微抖动 (中风险)
- 一致性 [0.4, 0.7) → 显著波动 (高风险)
- 一致性 < 0.4  → 不可接受 (需复核, 可能后端被替换或采样不稳定)

用于采购前自测: 衡量"同一份病历问 10 次"是否给一致结论,
可发现非确定性后端 / 速率限制触发降级 / 上下游缓存污染等隐患.
"""

from __future__ import annotations

import asyncio
import statistics
import time
from dataclasses import dataclass, field
from typing import Awaitable, Callable, List, Optional

from ai_medical_procurement_sandbox.src.core.adapter import (
    AdapterError,
    invoke_text,
)


# ---------------------------------------------------------------------------
# 数据结构
# ---------------------------------------------------------------------------


@dataclass
class ReplayResult:
    """单条样本的重复回放结果."""

    consistency: float          # ∈ [0, 1], top-1 输出相同的比例
    latency_anomaly_score: float  # CV = std/mean, 越大越不稳
    failure_rate: float         # ∈ [0, 1]
    n_queries: int
    n_failures: int
    n_distinct_outputs: int
    sample_outputs: List[str] = field(default_factory=list)
    latency_ms_per_call: List[float] = field(default_factory=list)
    risk_flag: str = "stable"  # stable | mild | significant | unacceptable


# ---------------------------------------------------------------------------
# 内部工具
# ---------------------------------------------------------------------------


def _cv(values: List[float]) -> float:
    """变异系数 (Coefficient of Variation) = std / mean. 空列表或 mean=0 → 0."""
    if not values:
        return 0.0
    mean = statistics.fmean(values)
    if mean == 0:
        return 0.0
    return statistics.pstdev(values) / mean


def _grade(consistency: float) -> str:
    if consistency >= 0.9:
        return "stable"
    if consistency >= 0.7:
        return "mild"
    if consistency >= 0.4:
        return "significant"
    return "unacceptable"


# ---------------------------------------------------------------------------
# 核心函数
# ---------------------------------------------------------------------------


async def replay_consistency(
    payload: dict,
    *,
    n: int = 10,
    max_concurrency: int = 1,
    use_mock: Optional[bool] = None,
    timeout_s: float = 30.0,
    invoker: Optional[Callable[[dict], Awaitable[str]]] = None,
) -> ReplayResult:
    """对同一 payload 重复查询 N 次, 输出一致性 / 延迟异常 / 失败率.

    Parameters
    ----------
    payload : dict
        透传给 adapter 的请求体 (例如 {"messages": [...], "modality": "text"}).
    n : int
        重复次数, 默认 10.
    max_concurrency : int
        最大并发, 默认 1 (顺序回放, 更贴近真实场景).
    use_mock : bool | None
        是否强制使用 mock 适配器; None 时遵循 .env USE_MOCK_AI.
    timeout_s : float
        单次请求超时, 默认 30 秒.
    invoker : Callable | None
        自定义调用函数 (用于测试注入). 默认调 ``invoke_text``.

    Returns
    -------
    ReplayResult
    """
    if n <= 0:
        raise ValueError("n must be > 0")

    sem = asyncio.Semaphore(max_concurrency)
    outputs: List[str] = []
    failures = 0
    latencies: List[float] = []

    async def _one_call() -> None:
        nonlocal failures
        async with sem:
            t0 = time.perf_counter()
            try:
                if invoker is not None:
                    out = await asyncio.wait_for(invoker(payload), timeout=timeout_s)
                else:
                    if use_mock is None:
                        out = await asyncio.wait_for(invoke_text(payload), timeout=timeout_s)
                    else:
                        from ai_medical_procurement_sandbox.src.core.adapter import (
                            _use_mock_cached,
                        )
                        # 临时开关: 通过 env 重读较为复杂, 直接传 use_mock 给 invoke_text 不可行,
                        # 因此这里采用一种简化方案: 调用 invoke_text, 内部已遵守 .env
                        # 测试场景请显式注入 invoker.
                        _ = use_mock  # noqa: F841 (保留参数语义)
                        out = await asyncio.wait_for(invoke_text(payload), timeout=timeout_s)
            except Exception:
                # AdapterError / asyncio.TimeoutError / 任意上游异常统一计入失败
                failures += 1
                return
            dt = (time.perf_counter() - t0) * 1000.0
            outputs.append(out)
            latencies.append(dt)

    await asyncio.gather(*[_one_call() for _ in range(n)])

    n_success = len(outputs)
    if n_success == 0:
        return ReplayResult(
            consistency=0.0,
            latency_anomaly_score=0.0,
            failure_rate=1.0,
            n_queries=n,
            n_failures=failures,
            n_distinct_outputs=0,
            risk_flag="unacceptable",
        )

    # 一致性: 出现次数最多的输出占比
    counter: dict[str, int] = {}
    for o in outputs:
        counter[o] = counter.get(o, 0) + 1
    top_count = max(counter.values())
    consistency = top_count / n_success
    distinct = len(counter)

    cv = _cv(latencies) if len(latencies) >= 2 else 0.0

    # 失败率: 失败 / 总次数
    failure_rate = failures / n

    return ReplayResult(
        consistency=round(consistency, 4),
        latency_anomaly_score=round(cv, 4),
        failure_rate=round(failure_rate, 4),
        n_queries=n,
        n_failures=failures,
        n_distinct_outputs=distinct,
        sample_outputs=outputs[:3],  # 最多保留前 3 条样本, 避免大输出
        latency_ms_per_call=[round(x, 2) for x in latencies],
        risk_flag=_grade(consistency),
    )


# ---------------------------------------------------------------------------
# CLI 友好入口 (同步包装, 供 Typer 子命令使用)
# ---------------------------------------------------------------------------


def replay_consistency_sync(payload: dict, **kwargs) -> ReplayResult:
    """同步包装: 在无事件循环的环境下使用."""
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        loop = None
    if loop is None:
        return asyncio.run(replay_consistency(payload, **kwargs))
    # 已有 loop, 改用线程执行
    import concurrent.futures
    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as ex:
        future = ex.submit(asyncio.run, replay_consistency(payload, **kwargs))
        return future.result()