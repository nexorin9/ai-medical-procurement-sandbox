# Web UI 截图 / 快照目录

本目录用于存放 Web UI（Vite dev server :5173 / 静态 dist/）的 HTML 快照与未来 SVG 截图。

## 一键抓取（HTML 快照）

```bash
# 1) 启动前端 dev server
cd src/web && npm run dev &

# 2) 等待 Vite 启动完成（约 5 秒）
sleep 5

# 3) 抓取 / /dashboard /run /report 四条路由的 HTML 快照
bash scripts/snapshot.sh --base http://localhost:5173
```

快照落盘后会被命名为：

- `_root.html`（/）
- `_dashboard.html`（/dashboard）
- `_run.html`（/run）
- `_report.html`（/report）

可作为「Web UI 视觉验证」证据挂到 OA 评审材料。

## 与 README 嵌入的关系

README 的「30 秒 demo 故事线」段落的截图位（如 ScoreBoard、RiskGradeCard、ScoringDashboard 等），
在 dist 渲染完成后可用浏览器 devtools 导出 PNG / SVG 替换占位文本。本目录仅做 HTML 抓取，
PNG/SVG 截图未来由人工或 Puppeteer / Playwright 补齐。

## 与 demo.sh 关系

`bash demo.sh` 默认带前端构建（`npm run build`），构建产物在 `src/web/dist/`。
如需运行 SPA，请：

```bash
cd src/web
npm run preview -- --port 4173
bash scripts/snapshot.sh --base http://localhost:4173
```