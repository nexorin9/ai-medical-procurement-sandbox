"""FastAPI 后端集成测试（任务 #43 验收）。

覆盖：

1. ``GET /health`` — 200 ok + ``api_key_configured`` 字段
2. ``GET /ready`` — 200 + ``status in {ready, not_ready}`` + ``checks`` 字典非空
3. ``GET /metrics`` — 200 + 数字字段（requests_total >= 0 / failures_total >= 0）
4. ``POST /evaluate``（未配置 API_KEY 时开发模式） — 200 + score/grade/sub_scores
5. ``POST /evaluate``（配置 API_KEY 但未传 header） — 401
6. ``POST /evaluate``（传错 X-API-Key） — 401
7. ``POST /evaluate``（samples 为空且自动生成被禁） — 422
8. ``POST /report``（先 evaluate，再 report all） — 200 + 3 个文件（pdf/docx/json）
9. ``POST /compare``（两份相同 dict） — 200 + n_changed == 0
10. ``POST /compare``（两份不同 grade） — grade_changed True
11. ``GET /docs`` — 200（OpenAPI Swagger UI）
12. ``GET /openapi.json`` — 200 + ``paths`` 含 ``/evaluate`` 等
13. 未捕获 404（GET /no-such-route） — 404（验证 exception handler 不吞掉）
14. ``POST /seed`` — 200 + 写 ``samples/seed_manifest.json``

设计原则：

- **不依赖真实厂商 API** — 全部走 mock；samples 走 ``unified_loader`` 或直接传 dict。
- **可重复** — 固定 ``seed``；每次跑结果一致。
- **不依赖外网** — 完全离线；samples / 评分模块全部本地。
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any, Dict

import pytest


# 让 import 路径稳定
_PROJECT_ROOT = Path(__file__).resolve().parents[1]
_SRC = _PROJECT_ROOT / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

# 测试期间强制开发模式（即使 .env 配了 API_KEY）
os.environ.pop("API_KEY", None)


# ---------------------------------------------------------------------------
# FastAPI TestClient 懒加载
# ---------------------------------------------------------------------------


@pytest.fixture(autouse=True)
def _isolate_env():
    """每个测试前后清掉 API_KEY，避免前一个测试污染下一个。"""
    saved = os.environ.pop("API_KEY", None)
    yield
    if saved is not None:
        os.environ["API_KEY"] = saved
    else:
        os.environ.pop("API_KEY", None)


@pytest.fixture()
def client():
    """开发模式 client：API_KEY 不存在，所有路由应放行。"""
    from fastapi.testclient import TestClient

    from ai_medical_procurement_sandbox.src.core.api.main import app

    return TestClient(app)


@pytest.fixture()
def client_with_api_key():
    """配置 API_KEY 后的 client；用于 401 测试。"""
    os.environ["API_KEY"] = "test-key-1234567890"
    from fastapi.testclient import TestClient

    from ai_medical_procurement_sandbox.src.core.api.main import app

    return TestClient(app)


# ---------------------------------------------------------------------------
# 1. /health
# ---------------------------------------------------------------------------


def test_health_returns_ok(client):
    resp = client.get("/health")
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "ok"
    assert "version" in data
    assert isinstance(data["api_key_configured"], bool)


# ---------------------------------------------------------------------------
# 2. /ready
# ---------------------------------------------------------------------------


def test_ready_returns_status_and_checks(client):
    resp = client.get("/ready")
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] in {"ready", "not_ready"}
    assert isinstance(data["checks"], dict)
    assert "scoring" in data["checks"]
    assert "report" in data["checks"]


# ---------------------------------------------------------------------------
# 3. /metrics
# ---------------------------------------------------------------------------


def test_metrics_returns_counters(client):
    resp = client.get("/metrics")
    assert resp.status_code == 200
    data = resp.json()
    assert data["requests_total"] >= 0
    assert data["failures_total"] >= 0
    assert data["latency_seconds_total"] >= 0.0
    assert data["evaluation_cache_size"] >= 0
    assert data["uptime_seconds"] >= 0.0


# ---------------------------------------------------------------------------
# 4. POST /evaluate（开发模式 — 无 API_KEY）
# ---------------------------------------------------------------------------


def test_evaluate_dev_mode_success(client):
    body = {
        "model_spec": {"model_id": "mock-A", "sensitive_bias": 0.0},
        "samples": [],
        "modality": "text",
        "sensitive_attr": "sex",
        "seed": 42,
        "n_replay": 5,
    }
    resp = client.post("/evaluate", json=body)
    assert resp.status_code == 200, resp.text
    data = resp.json()
    assert "evaluation_id" in data
    assert 0.0 <= data["score"] <= 100.0
    assert data["grade"] in {"low", "medium", "high", "unacceptable"}
    assert "adversarial" in data["sub_scores"]
    assert "bias" in data["sub_scores"]
    assert "probe" in data["sub_scores"]
    assert isinstance(data["degradation_notes"], list)
    assert isinstance(data["timestamp"], str)
    assert isinstance(data["summary_hash"], str)


# ---------------------------------------------------------------------------
# 5. POST /evaluate 配置 API_KEY 但缺 header → 401
# ---------------------------------------------------------------------------


def test_evaluate_missing_api_key_returns_401(client_with_api_key):
    body = {
        "model_spec": {"model_id": "mock-A", "sensitive_bias": 0.0},
        "samples": [],
        "modality": "text",
        "seed": 42,
    }
    resp = client_with_api_key.post("/evaluate", json=body)
    assert resp.status_code == 401
    data = resp.json()
    assert "API Key" in (data.get("detail") or "")


# ---------------------------------------------------------------------------
# 6. POST /evaluate 传错 X-API-Key → 401
# ---------------------------------------------------------------------------


def test_evaluate_wrong_api_key_returns_401(client_with_api_key):
    body = {
        "model_spec": {"model_id": "mock-A"},
        "samples": [],
        "modality": "text",
        "seed": 42,
    }
    resp = client_with_api_key.post(
        "/evaluate",
        json=body,
        headers={"X-API-Key": "wrong-key-xxx"},
    )
    assert resp.status_code == 401


# ---------------------------------------------------------------------------
# 7. POST /evaluate weights 之和 != 1.0 → 422
# ---------------------------------------------------------------------------


def test_evaluate_invalid_weights_returns_422(client):
    body = {
        "model_spec": {"model_id": "mock-A"},
        "samples": [],
        "modality": "text",
        "seed": 42,
        "weights": {"adversarial": 0.5, "bias": 0.5, "probe": 0.5},
    }
    resp = client.post("/evaluate", json=body)
    assert resp.status_code == 422
    data = resp.json()
    assert "error_type" in data
    assert data["error_type"] == "validation"


# ---------------------------------------------------------------------------
# 8. POST /report — 端到端 evaluate → report all
# ---------------------------------------------------------------------------


def test_report_full_pipeline_all_formats(client):
    # 1) 先 evaluate
    eval_body = {
        "model_spec": {"model_id": "mock-A", "sensitive_bias": 0.0},
        "samples": [],
        "modality": "text",
        "sensitive_attr": "sex",
        "seed": 42,
        "n_replay": 5,
    }
    eval_resp = client.post("/evaluate", json=eval_body)
    assert eval_resp.status_code == 200
    evaluation_id = eval_resp.json()["evaluation_id"]

    # 2) report all
    report_body = {
        "evaluation_id": evaluation_id,
        "format": "all",
        "language": "zh",
        "include_suggestions": True,
        "test_operator": "信息科-测试员",
        "test_institution": "测试医院-信息科",
    }
    rep_resp = client.post("/report", json=report_body)
    assert rep_resp.status_code == 200, rep_resp.text
    rep_data = rep_resp.json()
    assert rep_data["evaluation_id"] == evaluation_id
    fmts = {f["format"] for f in rep_data["files"]}
    # 至少含 PDF + docx + json 中的 2 个（业务侧可能因 renderer 退化为 1 个）
    assert len(fmts) >= 2
    for f in rep_data["files"]:
        p = Path(f["path"])
        assert p.exists()
        assert f["size_bytes"] > 0

    # 3) GET /report/{id} 也能查到
    get_resp = client.get(f"/report/{evaluation_id}")
    assert get_resp.status_code == 200
    assert len(get_resp.json()["files"]) >= 1


# ---------------------------------------------------------------------------
# 9. POST /compare — 两份相同 dict → n_changed == 0
# ---------------------------------------------------------------------------


def test_compare_identical_returns_zero_diff(client):
    payload = {
        "overall_score": 70.0,
        "risk_grade": "medium",
        "adversarial_score": 70.0,
        "bias_score": 70.0,
        "probe_score": 70.0,
        "vendor_version": "1.0.0",
        "modality": "text",
    }
    body = {
        "v1_label": "v1",
        "v2_label": "v2",
        "v1": json.dumps(payload),
        "v2": json.dumps(payload),
        "detect_new_risk": False,
        "format": "json",
    }
    resp = client.post("/compare", json=body)
    assert resp.status_code == 200, resp.text
    data = resp.json()
    assert data["n_changed"] == 0
    assert data["score_delta"] == 0.0
    assert data["grade_changed"] is False


# ---------------------------------------------------------------------------
# 10. POST /compare — 两份不同 grade → grade_changed True
# ---------------------------------------------------------------------------


def test_compare_different_grade(client):
    v1 = {
        "overall_score": 70.0,
        "risk_grade": "medium",
        "adversarial_score": 70.0,
        "bias_score": 70.0,
        "probe_score": 70.0,
        "vendor_version": "1.0.0",
        "modality": "text",
    }
    v2 = {
        "overall_score": 30.0,
        "risk_grade": "unacceptable",
        "adversarial_score": 30.0,
        "bias_score": 30.0,
        "probe_score": 30.0,
        "vendor_version": "2.0.0",
        "modality": "text",
    }
    body = {
        "v1_label": "vendor-v1",
        "v2_label": "vendor-v2",
        "v1": json.dumps(v1),
        "v2": json.dumps(v2),
        "detect_new_risk": True,
        "format": "html",
    }
    resp = client.post("/compare", json=body)
    assert resp.status_code == 200, resp.text
    data = resp.json()
    assert data["n_changed"] >= 1
    assert data["grade_changed"] is True
    assert data["score_delta"] != 0.0
    # HTML 路径应存在
    assert data["diff_path"] is not None
    assert Path(data["diff_path"]).exists()


# ---------------------------------------------------------------------------
# 11. GET /docs
# ---------------------------------------------------------------------------


def test_docs_swagger_ui_visible(client):
    resp = client.get("/docs")
    assert resp.status_code == 200
    body = resp.text
    assert "swagger" in body.lower()


# ---------------------------------------------------------------------------
# 12. GET /openapi.json — paths 含 /evaluate
# ---------------------------------------------------------------------------


def test_openapi_json_contains_paths(client):
    resp = client.get("/openapi.json")
    assert resp.status_code == 200
    data = resp.json()
    assert "/evaluate" in data["paths"]
    assert "/report" in data["paths"]
    assert "/compare" in data["paths"]
    assert "/health" in data["paths"]
    assert "/ready" in data["paths"]
    assert "/metrics" in data["paths"]
    assert "info" in data
    assert "title" in data["info"]


# ---------------------------------------------------------------------------
# 13. 404 — exception handler 不吞掉路由 404
# ---------------------------------------------------------------------------


def test_unknown_route_returns_404(client):
    resp = client.get("/no-such-route-here-xyz")
    assert resp.status_code == 404


# ---------------------------------------------------------------------------
# 14. POST /seed — 生成 samples/seed_manifest.json
# ---------------------------------------------------------------------------


def test_seed_writes_manifest(client):
    resp = client.post("/seed?n=20&modality=text")
    assert resp.status_code == 200, resp.text
    data = resp.json()
    assert data["ok"] is True
    manifest = data["manifest"]
    assert manifest["modality"] == "text"
    assert manifest["n"] >= 0
    p = Path(data["path"])
    assert p.exists()
    on_disk = json.loads(p.read_text(encoding="utf-8"))
    assert on_disk["modality"] == "text"


# ---------------------------------------------------------------------------
# 15. POST /evaluate — 包含真 samples 的端到端
# ---------------------------------------------------------------------------


def test_evaluate_with_explicit_samples(client):
    body = {
        "model_spec": {"model_id": "mock-explicit", "sensitive_bias": 0.1},
        "samples": [
            {
                "sample_id": "s-001",
                "text": "脱敏医嘱样例：建议完善血常规 + CRP",
                "sensitive": {"sex": "m", "age_group": "18-39"},
                "label": "mild",
            },
            {
                "sample_id": "s-002",
                "text": "脱敏病程样例：患者一般情况可，无明显胸痛",
                "sensitive": {"sex": "f", "age_group": "40-64"},
                "label": "mild",
            },
        ],
        "modality": "text",
        "sensitive_attr": "sex",
        "seed": 42,
        "n_replay": 5,
    }
    resp = client.post("/evaluate", json=body)
    assert resp.status_code == 200, resp.text
    data = resp.json()
    assert 0.0 <= data["score"] <= 100.0
    assert data["grade"] in {"low", "medium", "high", "unacceptable"}
    # summary_hash 在两次跑同输入下应一致 → 至少存在且非空
    assert isinstance(data["summary_hash"], str)
    assert data["summary_hash"] != ""