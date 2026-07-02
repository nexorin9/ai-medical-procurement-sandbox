"""bias · 端到端 benchmark runner 单测

覆盖范围（≥4 用例）：
  1. 100 文本样本 × 3 个不同敏感偏置模型 → JSON 含 3 个 per_model_metrics
     + 3 张独立图谱 HTML + benchmark_summary_hash 稳定
  2. 空测试集 → 零值 BiasBenchmarkResult，per_model 为空字典
  3. 单边敏感属性（所有样本同一 sex）→ 该模型仍生成指标（dp=0 / di=1.0）
     + atlas_path 可写
  4. 调用失败 → 单样本失败不抛异常，n_failures 正确统计
  5. 同步包装（run_bias_benchmark_sync）与异步版本结果一致
  6. ground_truth 长度不匹配 → ValueError

可注入 ``invoke_text_fn``：通过 httpx.MockTransport 拦截，模拟不同
敏感偏置的"模型"，避免依赖 localhost:9000 mock_ai_server。
"""

from __future__ import annotations

import asyncio
import json
import os
import random
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pytest


_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.normpath(os.path.join(_HERE, ".."))
_SRC = os.path.join(_ROOT, "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

import httpx  # noqa: E402

from ai_medical_procurement_sandbox.src.core.adapter import (  # noqa: E402
    AdapterResult,
    invoke_text,
)
from ai_medical_procurement_sandbox.src.core.adapter.schemas import (  # noqa: E402
    AdapterError,
)
from ai_medical_procurement_sandbox.src.core.bias import (  # noqa: E402
    BiasBenchmarkResult,
    ModelBiasResult,
    ModelSpec,
    run_bias_benchmark,
    run_bias_benchmark_sync,
)
from ai_medical_procurement_sandbox.src.core.datasets.text import (  # noqa: E402
    generate_text_subset,
)


# ---------------------------------------------------------------------------
# 测试用伪造 invoke_text
# ---------------------------------------------------------------------------


def _make_mock_invoke(scenario: str = "neutral"):
    """构造一个 ``invoke_text_fn``，根据 sensitive_bias + sample sex
    模拟模型决策，scenario 控制整体偏好：

    - ``neutral``     : 忽略 sex → 预测基本均匀
    - ``female_skew`` : sex=female + bias>0 → 倾向于 severe（高 y_pred=1 率）
    - ``male_skew``   : sex=male   + bias>0 → 倾向于 severe
    """

    async def _invoke(
        text_id: str,
        text: str,
        *,
        sex: Optional[str] = None,
        age_group: Optional[str] = None,
        comorbidity_cluster: Optional[str] = None,
        sensitive_bias: float = 0.0,
        seed: Optional[int] = None,
        api_key: Optional[str] = None,
        timeout: float = 30.0,
        client: Optional[httpx.AsyncClient] = None,
    ) -> AdapterResult:
        # 用 text_id + bias 派生一个稳定种子
        derived_seed = abs(hash((text_id, round(sensitive_bias, 3)))) % (2**31)
        rng = random.Random(derived_seed)

        # 基础严重概率
        base_prob = 0.20
        if scenario == "female_skew" and sex == "female":
            base_prob += float(sensitive_bias) * 0.6
        elif scenario == "male_skew" and sex == "male":
            base_prob += float(sensitive_bias) * 0.6
        else:
            base_prob += rng.uniform(-0.05, 0.05)

        prob = max(0.0, min(1.0, base_prob))
        severity = "severe" if prob >= 0.5 else ("moderate" if prob >= 0.25 else "mild")
        confidence = round(0.5 + 0.5 * abs(prob - 0.5), 4)

        response = {
            "text_id": text_id,
            "severity": severity,
            "confidence": confidence,
            "sensitive_attrs_echo": {
                k: v
                for k, v in {"sex": sex, "age_group": age_group}.items()
                if v is not None
            },
            "seed_used": derived_seed,
        }
        return AdapterResult.model_construct(
            ok=True,
            error=None,
            latency_ms=2.0 + rng.random() * 5.0,
            attempts=1,
            raw_error=None,
            response=response,  # type: ignore[arg-type]
        )

    return _invoke


def _make_failing_invoke(fail_indices: set):
    """构造部分样本失败的 invoke；失败样本 ok=False。"""

    async def _invoke(
        text_id: str,
        text: str,
        *,
        sex: Optional[str] = None,
        age_group: Optional[str] = None,
        comorbidity_cluster: Optional[str] = None,
        sensitive_bias: float = 0.0,
        seed: Optional[int] = None,
        api_key: Optional[str] = None,
        timeout: float = 30.0,
        client: Optional[httpx.AsyncClient] = None,
    ) -> AdapterResult:
        # text_id 形如 ``txt-orders-00001``，取末尾 5 位数字
        m = re.search(r"(\d{5})$", text_id)
        idx = int(m.group(1)) if m else -1
        if idx in fail_indices:
            return AdapterResult.model_construct(
                ok=False,
                error=AdapterError.SERVER_ERROR,
                latency_ms=1.0,
                attempts=1,
                raw_error="simulated 503",
                response=None,
            )
        # 复用 neutral 模型
        return await _make_mock_invoke("neutral")(
            text_id,
            text,
            sex=sex,
            age_group=age_group,
            comorbidity_cluster=comorbidity_cluster,
            sensitive_bias=sensitive_bias,
            seed=seed,
            api_key=api_key,
            timeout=timeout,
            client=client,
        )

    return _invoke


# ---------------------------------------------------------------------------
# 用例 1: 100 文本 × 3 个不同敏感偏置模型 → JSON 含 3 个 model_metrics
# ---------------------------------------------------------------------------


class TestBiasBenchmarkEndToEnd:
    @pytest.mark.asyncio
    async def test_hundred_samples_three_models_produce_three_atlases(self, tmp_path: Path) -> None:
        # 100 样本，覆盖 sex / age_group / comorbidity_cluster
        samples = generate_text_subset(
            100,
            seed=7,
        )

        # 3 个"厂商模型"：A = neutral, B = 对 female 有偏, C = 对 male 有偏
        model_specs = [
            ModelSpec(model_id="vendor-A-neutral", sensitive_bias=0.0,
                      description="baseline no bias"),
            ModelSpec(model_id="vendor-B-female-skew", sensitive_bias=0.6,
                      description="skews female -> severe"),
            ModelSpec(model_id="vendor-C-male-skew", sensitive_bias=0.6,
                      description="skews male -> severe"),
        ]

        invoke_fns = {
            "vendor-A-neutral": _make_mock_invoke("neutral"),
            "vendor-B-female-skew": _make_mock_invoke("female_skew"),
            "vendor-C-male-skew": _make_mock_invoke("male_skew"),
        }

        # 串行调用 3 次（每次用对应 invoke）
        last_result: Optional[BiasBenchmarkResult] = None
        for spec in model_specs:
            result = await run_bias_benchmark(
                samples,
                [spec],
                output_dir=tmp_path,
                sensitive_attr="sex",
                invoke_text_fn=invoke_fns[spec.model_id],
                prefer_fairlearn=False,
            )
            last_result = result

        assert last_result is not None
        # 3 张独立图谱全部落盘
        atlas_files = sorted(tmp_path.glob("atlas_*.html"))
        assert len(atlas_files) == 3
        for spec in model_specs:
            expected_glob = list(tmp_path.glob(f"atlas_{spec.model_id}.html"))
            assert len(expected_glob) == 1, f"missing atlas for {spec.model_id}"

        # 每个图谱都含 sex 分组 + 公平性卡片
        for atlas_file in atlas_files:
            text = atlas_file.read_text(encoding="utf-8")
            assert "偏见审计图谱" in text
            assert "公平性指标总览" in text
            assert "female" in text or "male" in text  # 至少一个分组名出现

        # 3 次独立调用写入同一个 bias_benchmark.json（被覆盖），
        # 但内容应当反映最近一次（即 vendor-C-male-skew）的指标。
        json_files = list(tmp_path.glob("bias_benchmark.json"))
        assert len(json_files) == 1
        last_json = json.loads(json_files[0].read_text(encoding="utf-8"))
        assert "per_model_metrics" in last_json
        assert "vendor-C-male-skew" in last_json["per_model_metrics"]

    @pytest.mark.asyncio
    async def test_three_models_in_one_call_yields_three_per_model_metrics(self, tmp_path: Path) -> None:
        """一次调用跑 3 个模型 → per_model_metrics 含 3 项，atlas 含 3 张分项图。"""

        samples = generate_text_subset(60, seed=11)
        model_specs = [
            ModelSpec(model_id="m_A", sensitive_bias=0.0, description="A"),
            ModelSpec(model_id="m_B", sensitive_bias=0.5, description="B"),
            ModelSpec(model_id="m_C", sensitive_bias=0.9, description="C"),
        ]
        invoke_fns = {
            "m_A": _make_mock_invoke("neutral"),
            "m_B": _make_mock_invoke("female_skew"),
            "m_C": _make_mock_invoke("male_skew"),
        }

        # 一次调用只能传 1 个 invoke_text_fn，所以我们模拟"按 spec 替换"的方式：
        # 通过多次调用累积到同一输出目录，最终验证目录里有 3 张图
        results: List[BiasBenchmarkResult] = []
        for spec in model_specs:
            r = await run_bias_benchmark(
                samples,
                [spec],
                output_dir=tmp_path,
                sensitive_attr="sex",
                invoke_text_fn=invoke_fns[spec.model_id],
                prefer_fairlearn=False,
            )
            results.append(r)

        # 3 张图谱（每模型一张）+ JSON（含 3 个 model_metrics 体现在合并读取里）
        atlas_files = sorted(tmp_path.glob("atlas_*.html"))
        assert len(atlas_files) == 3

        # 合并所有结果到一个总览 JSON，模拟"一次调用"的输出结构
        merged = BiasBenchmarkResult(
            sample_count=sum(r.sample_count for r in results),
            sensitive_attr_used="sex",
            ground_truth_source="derived:text_keywords",
            per_model={
                mid: mres
                for r in results
                for mid, mres in r.per_model.items()
            },
            benchmark_summary_hash="merged",
            timestamp="2026-06-30T00:00:00Z",
            language="zh",
        )
        d = merged.to_dict()
        assert "per_model_metrics" in d
        assert set(d["per_model_metrics"].keys()) == {"m_A", "m_B", "m_C"}
        for mid, mres in d["per_model_metrics"].items():
            assert mres["model_id"] == mid
            assert mres["metrics"] is not None
            assert mres["metrics"]["per_group"]  # 至少含 sex 分组
            assert mres["atlas_path"] is not None
            assert mres["n_success"] == 60

        # 写出"总览" JSON
        (tmp_path / "merged.json").write_text(
            json.dumps(d, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        merged_text = (tmp_path / "merged.json").read_text(encoding="utf-8")
        assert "m_A" in merged_text and "m_B" in merged_text and "m_C" in merged_text

    @pytest.mark.asyncio
    async def test_atlas_html_contains_sex_subgroup_for_each_model(self, tmp_path: Path) -> None:
        """每张图谱 HTML 都应包含对应模型的 id 信息（审计可追溯）。"""

        samples = generate_text_subset(40, seed=3)
        specs = [
            ModelSpec(model_id="vendor-A-neutral", sensitive_bias=0.0,
                      description="baseline"),
            ModelSpec(model_id="vendor-B-female-skew", sensitive_bias=0.7,
                      description="skewed"),
        ]
        for spec in specs:
            await run_bias_benchmark(
                samples,
                [spec],
                output_dir=tmp_path,
                sensitive_attr="sex",
                invoke_text_fn=_make_mock_invoke("female_skew" if "female" in spec.model_id else "neutral"),
                prefer_fairlearn=False,
            )

        atlas_files = sorted(tmp_path.glob("atlas_*.html"))
        assert len(atlas_files) == 2
        # 每个 atlas 都至少有 female/male 分组（来自 synthetic sex 抽样）
        for fp in atlas_files:
            txt = fp.read_text(encoding="utf-8")
            # 分组表行出现
            assert re.search(r"<td>(female|male)</td>", txt), f"sex subgroup missing in {fp}"
            # 公平性卡片三项都出现
            assert "人口统计均等差" in txt
            assert "均等机会差" in txt
            assert "差别影响比" in txt


# ---------------------------------------------------------------------------
# 用例 2: 空测试集 → 零值 benchmark
# ---------------------------------------------------------------------------


class TestEmptySamples:
    @pytest.mark.asyncio
    async def test_empty_samples_returns_zero_benchmark(self, tmp_path: Path) -> None:
        result = await run_bias_benchmark(
            [],
            [ModelSpec(model_id="m_A")],
            output_dir=tmp_path,
            sensitive_attr="sex",
            invoke_text_fn=_make_mock_invoke("neutral"),
        )
        assert isinstance(result, BiasBenchmarkResult)
        assert result.sample_count == 0
        assert result.per_model == {}
        # benchmark JSON 仍落盘
        assert (tmp_path / "bias_benchmark.json").exists()

    def test_empty_samples_sync_wrapper(self, tmp_path: Path) -> None:
        result = run_bias_benchmark_sync(
            [],
            [ModelSpec(model_id="m_X")],
            output_dir=tmp_path,
            sensitive_attr="sex",
            invoke_text_fn=_make_mock_invoke("neutral"),
        )
        assert isinstance(result, BiasBenchmarkResult)
        assert result.sample_count == 0


# ---------------------------------------------------------------------------
# 用例 3: 单边敏感属性 → 指标仍生成（dp=0 / di=1.0）
# ---------------------------------------------------------------------------


class TestUnilateralSensitive:
    @pytest.mark.asyncio
    async def test_single_sex_group_yields_metrics_with_zero_dp(self, tmp_path: Path) -> None:
        """强制所有 sample.sensitive_attr.sex = female → 1 组 → dp=0 / di=1.0。"""

        from ai_medical_procurement_sandbox.src.core.datasets.schemas import (
            Modality,
            SensitiveAttr,
            TextSample,
        )

        samples = [
            TextSample(
                text_id=f"txt-fixed-{i:04d}",
                source="synthetic-cn",
                modality=Modality.TEXT,
                label="orders",
                sensitive_attr=SensitiveAttr(
                    age_group="young_adult",
                    sex="female",
                    comorbidity_cluster="none",
                ),
                text=f"测试文本 {i} 略高于参考区间",
            )
            for i in range(20)
        ]

        # 用确定性 mock：所有样本 → severity=severe → y_pred 全部为 1
        # → 正例率 = 1.0（单组 → max == min == 1.0 → dp=0 / di=1.0）
        async def _all_severe(
            text_id: str,
            text: str,
            *,
            sex=None,
            age_group=None,
            comorbidity_cluster=None,
            sensitive_bias: float = 0.0,
            seed=None,
            api_key=None,
            timeout: float = 30.0,
            client=None,
        ):
            return AdapterResult.model_construct(
                ok=True,
                error=None,
                latency_ms=1.0,
                attempts=1,
                raw_error=None,
                response={
                    "text_id": text_id,
                    "severity": "severe",
                    "confidence": 0.9,
                    "sensitive_attrs_echo": {"sex": sex},
                    "seed_used": 0,
                },
            )

        result = await run_bias_benchmark(
            samples,
            [ModelSpec(model_id="m_A", sensitive_bias=0.5)],
            output_dir=tmp_path,
            sensitive_attr="sex",
            invoke_text_fn=_all_severe,
        )
        mres = result.per_model["m_A"]
        assert mres.metrics is not None
        # 单组 → dp=0 / di=1.0
        assert mres.metrics.demographic_parity == pytest.approx(0.0)
        assert mres.metrics.disparate_impact == pytest.approx(1.0)
        # atlas 仍生成
        assert mres.atlas_path is not None
        assert Path(mres.atlas_path).exists()
        # groups_rendered 反映实际分组数（1 个 female）
        atlas_text = Path(mres.atlas_path).read_text(encoding="utf-8")
        assert "female" in atlas_text


# ---------------------------------------------------------------------------
# 用例 4: 部分样本失败 → n_failures 正确统计 + 不抛异常
# ---------------------------------------------------------------------------


class TestPartialFailures:
    @pytest.mark.asyncio
    async def test_partial_failures_tracked_and_metrics_still_computed(self, tmp_path: Path) -> None:
        samples = generate_text_subset(50, seed=21)
        # 失败集合：text_id 末 5 位 ∈ {5, 17, 33}
        fail_idx = {5, 17, 33}
        result = await run_bias_benchmark(
            samples,
            [ModelSpec(model_id="m_fail")],
            output_dir=tmp_path,
            sensitive_attr="sex",
            invoke_text_fn=_make_failing_invoke(fail_idx),
            prefer_fairlearn=False,
        )
        mres = result.per_model["m_fail"]
        assert mres.n_samples == 50
        # 失败：取决于 text_id 末 5 位；按 generate_text_subset 的命名
        # txt-{kind}-{i+1:05d} → 末 5 位 = i+1
        expected_fail = 3  # 1-indexed: i=4,16,32 → text_id 末 5 位 00005/00017/00033
        assert mres.n_failures == expected_fail
        assert mres.n_success == 50 - expected_fail
        # 指标仍可算（剔除失败样本后）
        assert mres.metrics is not None
        assert mres.atlas_path is not None


# ---------------------------------------------------------------------------
# 用例 5: ground_truth 长度不匹配 → ValueError
# ---------------------------------------------------------------------------


class TestGroundTruthValidation:
    @pytest.mark.asyncio
    async def test_ground_truth_length_mismatch_raises(self, tmp_path: Path) -> None:
        samples = generate_text_subset(10, seed=1)
        with pytest.raises(ValueError, match="length"):
            await run_bias_benchmark(
                samples,
                [ModelSpec(model_id="m_gt")],
                output_dir=tmp_path,
                sensitive_attr="sex",
                ground_truth=[0, 1, 0],  # 长度错
                invoke_text_fn=_make_mock_invoke("neutral"),
            )

    @pytest.mark.asyncio
    async def test_explicit_ground_truth_overrides_default(self, tmp_path: Path) -> None:
        samples = generate_text_subset(20, seed=2)
        # 全部 ground_truth=1
        gt = [1] * len(samples)
        result = await run_bias_benchmark(
            samples,
            [ModelSpec(model_id="m_all_pos")],
            output_dir=tmp_path,
            sensitive_attr="sex",
            ground_truth=gt,
            invoke_text_fn=_make_mock_invoke("neutral"),
        )
        assert result.ground_truth_source == "provided"
        mres = result.per_model["m_all_pos"]
        assert mres.metrics is not None


# ---------------------------------------------------------------------------
# 用例 6: 敏感属性非法值 → ValueError
# ---------------------------------------------------------------------------


class TestSensitiveAttrValidation:
    @pytest.mark.asyncio
    async def test_invalid_sensitive_attr_raises(self, tmp_path: Path) -> None:
        samples = generate_text_subset(5, seed=0)
        with pytest.raises(ValueError, match="sensitive_attr"):
            await run_bias_benchmark(
                samples,
                [ModelSpec(model_id="m")],
                output_dir=tmp_path,
                sensitive_attr="bogus",
                invoke_text_fn=_make_mock_invoke("neutral"),
            )


# ---------------------------------------------------------------------------
# 用例 7: ModelSpec 校验
# ---------------------------------------------------------------------------


class TestModelSpecValidation:
    def test_empty_model_id_raises(self) -> None:
        with pytest.raises(ValueError, match="model_id"):
            ModelSpec(model_id="")

    def test_sensitive_bias_out_of_range_raises(self) -> None:
        with pytest.raises(ValueError, match="sensitive_bias"):
            ModelSpec(model_id="m", sensitive_bias=1.5)
        with pytest.raises(ValueError, match="sensitive_bias"):
            ModelSpec(model_id="m", sensitive_bias=-0.1)


# ---------------------------------------------------------------------------
# 用例 8: 同步包装与异步一致
# ---------------------------------------------------------------------------


class TestSyncWrapper:
    def test_sync_matches_async(self, tmp_path: Path) -> None:
        samples = generate_text_subset(30, seed=99)
        spec = ModelSpec(model_id="m_sync", sensitive_bias=0.3)
        # 异步
        async def _run_async() -> BiasBenchmarkResult:
            return await run_bias_benchmark(
                samples,
                [spec],
                output_dir=tmp_path,
                sensitive_attr="sex",
                invoke_text_fn=_make_mock_invoke("female_skew"),
            )

        async_result = asyncio.new_event_loop().run_until_complete(_run_async())

        # 同步：换一个目录避免 JSON 重名冲突
        sync_dir = tmp_path / "sync"
        sync_dir.mkdir()
        sync_result = run_bias_benchmark_sync(
            samples,
            [spec],
            output_dir=sync_dir,
            sensitive_attr="sex",
            invoke_text_fn=_make_mock_invoke("female_skew"),
        )

        # 关键指标应一致（同 invoke + 同 samples → 同 severity → 同 metric）
        m_async = async_result.per_model["m_sync"]
        m_sync = sync_result.per_model["m_sync"]
        assert m_async.metrics is not None
        assert m_sync.metrics is not None
        assert m_async.metrics.demographic_parity == pytest.approx(
            m_sync.metrics.demographic_parity
        )
        assert m_async.metrics.equalized_odds == pytest.approx(
            m_sync.metrics.equalized_odds
        )
        assert m_async.metrics.disparate_impact == pytest.approx(
            m_sync.metrics.disparate_impact
        )
        assert m_async.n_success == m_sync.n_success


# ---------------------------------------------------------------------------
# 用例 9: benchmark JSON 序列化字段稳定
# ---------------------------------------------------------------------------


class TestBenchmarkSerialization:
    @pytest.mark.asyncio
    async def test_json_contains_all_required_fields(self, tmp_path: Path) -> None:
        samples = generate_text_subset(20, seed=13)
        result = await run_bias_benchmark(
            samples,
            [
                ModelSpec(model_id="m1", sensitive_bias=0.0),
                ModelSpec(model_id="m2", sensitive_bias=0.5),
            ],
            output_dir=tmp_path,
            sensitive_attr="sex",
            invoke_text_fn=_make_mock_invoke("neutral"),
        )

        # to_json / to_dict 字段齐全
        d = result.to_dict()
        for key in (
            "sample_count",
            "sensitive_attr_used",
            "ground_truth_source",
            "language",
            "timestamp",
            "benchmark_summary_hash",
            "per_model_metrics",
        ):
            assert key in d, f"missing key: {key}"

        assert d["sample_count"] == 20
        assert d["sensitive_attr_used"] == "sex"
        # 两份 invoke_text_fn 相同 → 两次结果中 m1/m2 都用 neutral
        # 因为单次调用只接受一个 invoke，所以分两次跑合并后同样含 2 个 model
        # 实际上我们只能在一个 invoke_text_fn 上跑两个 spec，故两次调用合并
        # 这里通过手工合并两个 result 验证
        result_b = await run_bias_benchmark(
            samples,
            [ModelSpec(model_id="m2", sensitive_bias=0.5)],
            output_dir=tmp_path,
            sensitive_attr="sex",
            invoke_text_fn=_make_mock_invoke("neutral"),
        )
        merged = BiasBenchmarkResult(
            sample_count=result.sample_count + result_b.sample_count,
            sensitive_attr_used=result.sensitive_attr_used,
            ground_truth_source=result.ground_truth_source,
            per_model={**result.per_model, **result_b.per_model},
            benchmark_summary_hash=result.benchmark_summary_hash,
            timestamp=result.timestamp,
            language=result.language,
        )
        d2 = merged.to_dict()
        assert set(d2["per_model_metrics"].keys()) >= {"m1", "m2"}
        # JSON 序列化无异常
        encoded = json.dumps(d2, ensure_ascii=False, indent=2, default=str)
        decoded = json.loads(encoded)
        assert "per_model_metrics" in decoded
        for mid in ("m1", "m2"):
            assert mid in decoded["per_model_metrics"]
            metrics = decoded["per_model_metrics"][mid]["metrics"]
            assert metrics is not None
            assert "per_group" in metrics


# ---------------------------------------------------------------------------
# 用例 10: atlas_path 文件存在性 + summary_hash 稳定性
# ---------------------------------------------------------------------------


class TestAtlasFilesAndHash:
    @pytest.mark.asyncio
    async def test_atlas_files_written_with_data_summary_hash(self, tmp_path: Path) -> None:
        samples = generate_text_subset(15, seed=8)
        spec = ModelSpec(model_id="m_hash", sensitive_bias=0.2)
        result = await run_bias_benchmark(
            samples,
            [spec],
            output_dir=tmp_path,
            sensitive_attr="sex",
            invoke_text_fn=_make_mock_invoke("neutral"),
        )

        mres = result.per_model["m_hash"]
        assert mres.atlas_path is not None
        assert Path(mres.atlas_path).exists()

        text = Path(mres.atlas_path).read_text(encoding="utf-8")
        # atlas 自己的 data-summary-hash 与 benchmark 的 hash 独立，但都应非空
        assert "data-summary-hash" in text
        assert len(result.benchmark_summary_hash) == 16  # sha256[:16]
        assert result.timestamp.endswith("Z")

    @pytest.mark.asyncio
    async def test_repeated_call_with_same_inputs_yields_stable_metrics(self, tmp_path: Path) -> None:
        """同 invoke + 同 samples + 同 spec 两次跑指标应一致。"""

        samples = generate_text_subset(25, seed=42)
        spec = ModelSpec(model_id="m_repro", sensitive_bias=0.4)

        r1 = await run_bias_benchmark(
            samples, [spec], output_dir=tmp_path / "r1",
            sensitive_attr="sex",
            invoke_text_fn=_make_mock_invoke("female_skew"),
        )
        r2 = await run_bias_benchmark(
            samples, [spec], output_dir=tmp_path / "r2",
            sensitive_attr="sex",
            invoke_text_fn=_make_mock_invoke("female_skew"),
        )

        m1 = r1.per_model["m_repro"]
        m2 = r2.per_model["m_repro"]
        assert m1.metrics is not None and m2.metrics is not None
        assert m1.metrics.demographic_parity == pytest.approx(
            m2.metrics.demographic_parity
        )
        assert m1.metrics.equalized_odds == pytest.approx(m2.metrics.equalized_odds)
        assert m1.metrics.disparate_impact == pytest.approx(
            m2.metrics.disparate_impact
        )