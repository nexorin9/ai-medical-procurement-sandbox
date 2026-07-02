#!/usr/bin/env bash
# ai-medical-procurement-sandbox · 一键 demo
#
# 用法：
#   bash demo.sh                 # 完整跑（venv + pip install + npm install + 启动 mock + 跑端到端 + 导出 PDF）
#   bash demo.sh --no-venv       # 跳过 venv 创建（CI 用）
#   bash demo.sh --no-frontend   # 跳过前端构建
#
# 退出码：
#   0 = 全部成功
#   1 = 评测失败
#   2 = PII 自检失败
#   3 = 端口冲突
#
# 设计：
#   - 默认走 mock AI（端口 9000），无需任何真实 vendor API Key
#   - 评测结果落盘到 demo_output/，便于人工核验
#   - 日志同步写入 demo.log（编排层 watchdog 用）

set -euo pipefail

# ---- 参数 ----
SKIP_VENV=0
SKIP_FRONTEND=0
for arg in "$@"; do
    case "$arg" in
        --no-venv) SKIP_VENV=1 ;;
        --no-frontend) SKIP_FRONTEND=1 ;;
        *) echo "[demo.sh] 未知参数: $arg" ; exit 1 ;;
    esac
done

# ---- 路径 ----
ROOT="$(cd "$(dirname "$0")" && pwd)"
LOG="$ROOT/demo.log"
OUTPUT_DIR="$ROOT/demo_output"
mkdir -p "$OUTPUT_DIR"

log() { echo "[$(date '+%H:%M:%S')] $*" | tee -a "$LOG" ; }

log "============================================="
log "ai-medical-procurement-sandbox demo 开始"
log "ROOT=$ROOT"
log "============================================="

# ---- 1) venv ----
if [[ "$SKIP_VENV" -eq 0 ]]; then
    if [[ ! -d "$ROOT/.venv" ]]; then
        log "[1/7] 创建 .venv ..."
        python3 -m venv "$ROOT/.venv" >>"$LOG" 2>&1
    fi
    # shellcheck disable=SC1091
    source "$ROOT/.venv/bin/activate"
    log "[1/7] venv 已激活：$(which python)"
fi

# ---- 2) pip install ----
log "[2/7] pip install -e . ..."
pip install -e . >>"$LOG" 2>&1 || {
    log "pip install 失败（详见 $LOG）"
    exit 1
}

# ---- 3) npm install + build ----
if [[ "$SKIP_FRONTEND" -eq 0 ]]; then
    if [[ -d "$ROOT/src/web" ]]; then
        log "[3/7] npm install ..."
        (cd "$ROOT/src/web" && npm install) >>"$LOG" 2>&1 || {
            log "npm install 失败（详见 $LOG）"
            exit 1
        }
    else
        log "[3/7] 跳过前端（src/web 不存在）"
    fi
else
    log "[3/7] 跳过前端构建（--no-frontend）"
fi

# ---- 4) 启动 mock AI（后台） ----
log "[4/7] 启动 mock AI :9000 ..."
if lsof -i :9000 >/dev/null 2>&1; then
    log "端口 9000 已被占用；尝试复用"
else
    nohup python -m ai_medical_procurement_sandbox.src.core.adapter.mock_runner >>"$LOG" 2>&1 &
    MOCK_PID=$!
    echo "$MOCK_PID" > "$OUTPUT_DIR/mock.pid"
    sleep 3
fi

# ---- 5) 启动 FastAPI（后台） ----
log "[5/7] 启动 FastAPI :8000 ..."
if lsof -i :8000 >/dev/null 2>&1; then
    log "端口 8000 已被占用；尝试复用"
else
    nohup uvicorn ai_medical_procurement_sandbox.src.core.api.main:app --port 8000 >>"$LOG" 2>&1 &
    API_PID=$!
    echo "$API_PID" > "$OUTPUT_DIR/api.pid"
    sleep 3
fi

# ---- 6) 跑端到端评分（CLI） ----
log "[6/7] ai-sandbox evaluate run ..."
if ! ai-sandbox evaluate run \
    --vendor mock-vendor-A \
    --samples 30 \
    --modality text \
    --output "$OUTPUT_DIR/scoring_output.json" \
    >>"$LOG" 2>&1; then
    log "evaluate run 失败（详见 $LOG）"
    exit 1
fi

# ---- 7) 导出 NMPA 报告 ----
log "[7/7] ai-sandbox report render ..."
if ! ai-sandbox report render \
    --scoring "$OUTPUT_DIR/scoring_output.json" \
    --output "$OUTPUT_DIR/nmpa_report" \
    --vendor mock-vendor-A \
    --modality text \
    --samples 30 \
    --operator "信息科-张三" \
    --institution "测试医院" \
    >>"$LOG" 2>&1; then
    log "report render 失败（详见 $LOG）"
    exit 1
fi

log "============================================="
log "demo 完成 ✓"
log "评分 JSON: $OUTPUT_DIR/scoring_output.json"
log "NMPA 报告: $OUTPUT_DIR/nmpa_report/"
log "完整日志: $LOG"
log "============================================="
exit 0