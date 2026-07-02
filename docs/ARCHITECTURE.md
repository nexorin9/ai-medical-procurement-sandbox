# ARCHITECTURE.md · ai-medical-procurement-sandbox

## 一句话架构

`adapter → datasets → 三大基准引擎（adversarial / bias / probe）→ scoring → report → web UI / CLI / FastAPI`

## 模块调用链

```
                  ┌──────────────────────────────────┐
                  │  外部候选厂商模型 API（OpenAI 兼容）│
                  └────────────┬─────────────────────┘
                               │ (USE_MOCK_AI=true 时走本地 mock :9000)
                               ▼
                ┌────────────────────────────────────┐
                │ ① adapter（OpenAI-compat + mock）   │
                │   invoke_text / image / timeseries │
                └────────────┬───────────────────────┘
                             ▼
       ┌────────────────────────────────────────────────┐
       │ ② datasets（脱敏合成）                          │
       │   imaging · text · timeseries · unified_loader │
       └──────────────────────┬─────────────────────────┘
                              ▼
   ┌──────────────────────────────────────────────────────────┐
   │ ③ 三大基准引擎（并行）                                     │
   │  - adversarial：4 医疗专用 + 3 ART 通用扰动                  │
   │  - bias：Fairlearn + AIF360 三切片                         │
   │  - probe：watermark + MI + replay                          │
   └──────────────────────┬───────────────────────────────────┘
                          ▼
   ┌──────────────────────────────────────────────────────────┐
   │ ④ scoring（核心⑥）                                        │
   │  - weighted_aggregate（0.4 / 0.3 / 0.3）                  │
   │  - map_to_grade（低/中/高/不可接受）                        │
   │  - edge_cases（6 类边界降级）                              │
   │  - explainer（SHAP KernelExplainer + Integrated Gradients）│
   │  - baseline_compare（与厂商白皮书 diff）                   │
   │  - horizontal_compare（多模型横评）                        │
   └──────────────────────┬───────────────────────────────────┘
                          ▼
   ┌──────────────────────────────────────────────────────────┐
   │ ⑤ report（核心⑦）                                        │
   │  - nmpa_mapper（→ 指导原则字段）                          │
   │  - pdf_renderer（reportlab，含签字位）                    │
   │  - docx_renderer（python-docx）                          │
   │  - json_exporter（含 JSON Lines 审计 log）                │
   │  - fix_suggester（规则 + 可选 LLM 润色）                  │
   └──────────────────────┬───────────────────────────────────┘
                          ▼
       ┌──────────────────────────────────────────┐
       │ ⑥ 三种消费入口                             │
       │  - Web UI（Vite + React + TS + Fastify）  │
       │  - CLI（Typer: ai-sandbox ...）            │
       │  - FastAPI REST（:8000）                  │
       └──────────────────────────────────────────┘
```

## 关键文件落点

| 模块 | 路径 | 任务 # |
|------|------|--------|
| Adapter | `src/core/adapter/` | #5–7 |
| Datasets | `src/core/datasets/` | #8–11 |
| Adversarial | `src/core/adversarial/` | #12–15 |
| Bias | `src/core/bias/` | #16–18 |
| Probe | `src/core/probe/` | #19–21 |
| Scoring | `src/core/scoring/` | #22–28（核心⑥） |
| Report | `src/core/report/` | #29–34（核心⑦） |
| Compare | `src/core/compare/` | #41–42 |
| Web UI | `src/web/src/` | #35–40（核心⑧） |
| FastAPI | `src/core/api/` | #43 |
| CLI | `src/core/cli/` | #44 |

## 30 秒 demo 故事线

1. **打开 Web UI**（`http://localhost:5173`），Dashboard 显示三家候选厂商横向评分对比。
2. 进入 **/run**，选厂商 A、模态「影像」、样本 200，点「开始」 → 30 秒出评分。
3. **RiskGradeCard** 顶部显示彩色块 + 总分；**ScoringDashboard** 三类分项柱状图（对抗 45 / 偏见 72 / 探针 58）。
4. 拖动 **WeightSliders** 调对抗权重 → 总分实时重算。
5. **AttributionView** 显示 SHAP / IG 归因 — 风险主要来自对抗扰动。
6. **/report**，点「导出 PDF」 → 下载含信息科 / 医务 / 法务三栏签字位 + NMPA 字段表 + 审计 trail 的报告。
7. 把 PDF 挂到 OA 采购评估会签单，存档。

## 关键边界与反 ban list

- ❌ 不扮演「AI 检察官 / AI 法官」定罪 — 仅有量化评分 + 风险等级 + 修复建议
- ❌ 不接 NMPA 注册申报流程 — 仅「采购前自测」
- ❌ 不要求院内真实数据上传厂商 API — 全部测试集为脱敏合成
- ❌ 不替代临床医生最终判断 — 仅为采购评估辅助证据

## 部署形态

- **本地开发**：venv + npm run dev（默认）
- **demo 一键**：`bash demo.sh`（venv + mock + 评测 + 报告一次跑通）
- **Docker Compose**：见 `docker-compose.yml`（Phase 4 任务 #45）