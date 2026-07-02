"""test_cli · CLI 子命令集成测试（任务 #44）

设计要点：

1. **Typer 的 CliRunner** — 通过 ``typer.testing.CliRunner`` 调
   ``ai-sandbox`` 子命令，避免 fork 进程。
2. **mock invoker 注入** — 评测 pipeline 接受 ``invoke_text_fn`` 注入，
   测试用 httpx MockTransport 等价物；为减少耦合，**不在测试里跑
   真 HTTP**，而是直接用 pipeline 的底层函数 + 假样本构造 ScoringOutput。
3. **子命令 help / 端到端 smoke** — 既校验每个 subcommand 的 help 输出
   非空，也跑一遍最小端到端（evaluate run + report render）确认
   pipeline 串联无误。
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import pytest
from typer.testing import CliRunner

from ai_medical_procurement_sandbox.src.core.cli import build_app

runner = CliRunner()
app = build_app()


# ---------------------------------------------------------------------------
# help / 子命令注册
# ---------------------------------------------------------------------------


def test_root_help_contains_subs() -> None:
    result = runner.invoke(app, ["--help"], catch_exceptions=False)
    assert result.exit_code == 0
    assert "evaluate" in result.stdout
    assert "report" in result.stdout
    assert "compare" in result.stdout
    assert "seed" in result.stdout


def test_evaluate_help() -> None:
    result = runner.invoke(app, ["evaluate", "--help"], catch_exceptions=False)
    assert result.exit_code == 0
    assert "--vendor" in result.stdout
    assert "--samples" in result.stdout
    assert "--modality" in result.stdout


def test_report_help() -> None:
    result = runner.invoke(app, ["report", "render", "--help"], catch_exceptions=False)
    assert result.exit_code == 0
    assert "--scoring" in result.stdout
    assert "--output" in result.stdout


def test_compare_help() -> None:
    result = runner.invoke(app, ["compare", "diff", "--help"], catch_exceptions=False)
    assert result.exit_code == 0
    assert "--v1" in result.stdout
    assert "--v2" in result.stdout


def test_seed_help() -> None:
    result = runner.invoke(app, ["seed", "generate", "--help"], catch_exceptions=False)
    assert result.exit_code == 0
    assert "--modality" in result.stdout
    assert "--samples" in result.stdout


# ---------------------------------------------------------------------------
# seed generate（无外部依赖，直接落盘）
# ---------------------------------------------------------------------------


def test_seed_generate_text(tmp_path: Path) -> None:
    out = tmp_path / "seed.json"
    result = runner.invoke(
        app,
        ["seed", "generate", "--modality", "text", "--samples", "20", "--output", str(out)],
        catch_exceptions=False,
    )
    assert result.exit_code == 0, result.stdout
    data = json.loads(out.read_text(encoding="utf-8"))
    assert data["modality"] == "text"
    assert data["n_samples"] == 20
    assert len(data["samples"]) == 20


# ---------------------------------------------------------------------------
# evaluate run + report render（端到端 smoke）
# ---------------------------------------------------------------------------


def test_evaluate_run_writes_scoring_json(tmp_path: Path) -> None:
    out = tmp_path / "scoring.json"
    result = runner.invoke(
        app,
        [
            "evaluate",
            "run",
            "--vendor", "mock-vendor-A",
            "--samples", "10",
            "--modality", "text",
            "--output", str(out),
            "--quiet",
        ],
        catch_exceptions=False,
    )
    # 即便 score 偏低（边界 mock），pipeline 仍会落盘；exit_code=0
    assert result.exit_code == 0, result.stdout
    assert out.exists()
    data = json.loads(out.read_text(encoding="utf-8"))
    assert "score" in data
    assert "grade" in data
    assert "sub_scores" in data
    assert "benchmark_summary_hash" in data
    assert data["grade"] in ("low", "medium", "high", "unacceptable")


def test_evaluate_run_then_report_render(tmp_path: Path) -> None:
    """端到端 smoke：evaluate run → report render 一次跑通。"""
    scoring = tmp_path / "scoring.json"
    report_dir = tmp_path / "report_out"

    # 1) 评测
    r1 = runner.invoke(
        app,
        [
            "evaluate", "run",
            "--vendor", "mock-vendor-A",
            "--samples", "10",
            "--modality", "text",
            "--output", str(scoring),
            "--quiet",
        ],
        catch_exceptions=False,
    )
    assert r1.exit_code == 0, r1.stdout
    assert scoring.exists()

    # 2) 报告
    r2 = runner.invoke(
        app,
        [
            "report", "render",
            "--scoring", str(scoring),
            "--output", str(report_dir),
            "--vendor", "mock-vendor-A",
            "--modality", "text",
            "--samples", "10",
            "--operator", "信息科-测试",
            "--institution", "测试医院",
        ],
        catch_exceptions=False,
    )
    assert r2.exit_code == 0, r2.stdout

    # 3) 验证三格式落盘
    assert (report_dir / "nmpa_report.pdf").exists()
    assert (report_dir / "nmpa_report.docx").exists()
    assert (report_dir / "nmpa_report.json").exists()
    assert (report_dir / "audit_log.jsonl").exists()
    pdf_size = (report_dir / "nmpa_report.pdf").stat().st_size
    assert pdf_size >= 5 * 1024  # PDF ≥ 5KB


# ---------------------------------------------------------------------------
# compare diff（两份假 ScoringOutput JSON）
# ---------------------------------------------------------------------------


def _fake_scoring(grade: str, score: float, sub: dict) -> dict:
    return {
        "score": score,
        "grade": grade,
        "sub_scores": sub,
        "weights": {"adversarial_score": 0.4, "bias_score": 0.3, "probe_score": 0.3},
        "benchmark_summary_hash": "deadbeef",
        "timestamp": "2025-01-01T00:00:00Z",
    }


def test_compare_diff_writes_artifacts(tmp_path: Path) -> None:
    v1 = _fake_scoring("medium", 70.0, {"adversarial_score": 70.0, "bias_score": 75.0, "probe_score": 65.0})
    v2 = _fake_scoring("medium", 68.0, {"adversarial_score": 60.0, "bias_score": 75.0, "probe_score": 70.0})
    v1_path = tmp_path / "v1.json"
    v2_path = tmp_path / "v2.json"
    v1_path.write_text(json.dumps(v1), encoding="utf-8")
    v2_path.write_text(json.dumps(v2), encoding="utf-8")
    out = tmp_path / "compare_out"

    result = runner.invoke(
        app,
        [
            "compare", "diff",
            "--v1", str(v1_path),
            "--v2", str(v2_path),
            "--output", str(out),
        ],
        catch_exceptions=False,
    )
    assert result.exit_code == 0, result.stdout
    assert (out / "diff.json").exists()
    assert (out / "diff.html").exists()
    assert (out / "diff.docx").exists()
    diff_data = json.loads((out / "diff.json").read_text(encoding="utf-8"))
    assert "diff" in diff_data
    assert "new_risk_dimensions" in diff_data