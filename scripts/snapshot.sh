#!/usr/bin/env bash
# scripts/snapshot.sh · 抓 Web UI HTML 快照到 docs/screenshots/
#
# 用法：
#   bash scripts/snapshot.sh                   # 默认抓 /dashboard /run /report
#   bash scripts/snapshot.sh --base http://localhost:5173
#
# 前置条件：
#   - Vite dev server 在 :5173（npm run dev）或 FastAPI :8000 暴露 HTML
#   - curl 可用
#
# 退出码：
#   0 = 全部抓到
#   1 = 至少一个 URL 抓失败

set -euo pipefail

BASE="${SNAPSHOT_BASE:-http://localhost:5173}"
OUT_DIR="$(cd "$(dirname "$0")/.." && pwd)/docs/screenshots"
mkdir -p "$OUT_DIR"

for arg in "$@"; do
    case "$arg" in
        --base) shift; BASE="${1:-http://localhost:5173}" ;;
    esac
done

ROUTES=(
    "/"
    "/dashboard"
    "/run"
    "/report"
)

failed=0
for r in "${ROUTES[@]}"; do
    url="${BASE}${r}"
    fname="${OUT_DIR}/$(echo "$r" | tr '/' '_').html"
    if curl -sS -D - "$url" -o "$fname" >>"$OUT_DIR/_curl.log" 2>&1; then
        echo "[snapshot] ✓ ${url} → ${fname}"
    else
        echo "[snapshot] ✗ ${url} 抓取失败"
        failed=1
    fi
done

if [[ "$failed" -eq 0 ]]; then
    echo "[snapshot] 全部快照已落盘：$OUT_DIR"
    exit 0
else
    echo "[snapshot] 至少一条 URL 抓取失败（详见 $OUT_DIR/_curl.log）"
    exit 1
fi