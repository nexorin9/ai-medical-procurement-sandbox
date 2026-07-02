# 医疗 AI 采购前自测沙盘（ai-medical-procurement-sandbox）

> 信息科 + 医务联合使用的 **AI 模型采购前自测沙盘**。在签合同 / 走招标之前，对候选医疗 AI 模型的 API 跑 **对抗扰动 / 偏见切片 / 输入探针** 三类可复现基准，输出量化评分（0–100）+ 风险等级 + **NMPA《人工智能医疗器械注册审查指导原则》字段映射报告**（PDF / docx / JSON 三格式），一键导出**采购评估会签单附件**。

---

## 项目简介

医院信息科或医务科在引入第三方 AI 模型（影像辅助诊断、文本病历生成、ICU 风险预测等）之前，往往只能依赖厂商提供的技术白皮书与演示 demo，缺乏**医院侧可独立复现、可横向对比、可审计留痕**的入网评估手段。本沙盘正是为这一痛点设计：

- **自测，不送测**：不需要把院内真数据上传给厂商，所有测试集均为**脱敏合成数据**（影像 / 文本 / 时序三模态）。
- **三类基准**：对抗扰动（呼吸运动伪影 / ART FGSM/PGD 等）衡量鲁棒性；偏见切片（年龄 / 性别 / 基础病）衡量公平性；输入探针（水印 / 成员推断 / 重放）衡量隐私与一致性。
- **量化评分**：三类分项 → 加权聚合 → **0–100 总分** + **低 / 中 / 高 / 不可接受** 四档风险等级。
- **NMPA 合规映射**：评分结果自动填充《人工智能医疗器械注册审查指导原则》要求的数据来源 / 测试集 / 风险等级 / 缓解措施 / 时间戳 / 测试人等字段。
- **会签单附件**：报告一键导出 **PDF / docx / JSON**，带信息科 / 医务 / 法务三栏签字位与全流程审计 trail。
- **横向对比**：同一组测试集在多个候选厂商模型上跑评分，输出对比表——避免「厂商 A 80 分 vs 厂商 B 85 分，谁更适合我们？」这种主观判断。

---

## 触发场景

**信息科 / 医务在采购评估会上需要回答的问题：**

1. 这家厂商的 AI 模型在**临床常见扰动**（呼吸运动伪影、扫描条带、切片错位）下鲁棒性如何？
2. 模型在不同**敏感人群**（老年 / 儿童 / 合并基础病人群）上是否存在**显著性能差异**？
3. 模型是否**记忆 / 泄露**了训练数据？同一份病历输入两次，输出是否一致？
4. 厂商白皮书写的 92% accuracy，我们自己跑能不能复现？差异在哪？
5. 评审会上需要一份**带签字位、可审计留痕的合规报告**（NMPA 字段映射），而不是一份 PPT。

**验收故事（一句话版）**：信息科把候选厂商模型 A 的 API endpoint + API Key 写进 `.env`，跑 `ai-sandbox evaluate --vendor A --samples 200`，30 秒内出 PDF + docx 报告（含三类分项柱状图、风险等级卡片、NMPA 字段表、三栏签字位），与会签单一起走 OA 流程。

---

## 三类基准

| 维度 | 衡量什么 | 工具链 | 输出分项 |
|------|----------|--------|----------|
| **对抗扰动** | 模型在临床常见扰动 / 对抗样本下输出稳定性 | 4 种医疗专用扰动（呼吸运动 / 切片错位 / 缩微网格 / 扫描条带）+ 3 种 ART 通用扰动（FGSM / PGD / PixelMask） | `adversarial_score` 0–100 |
| **偏见切片** | 模型在不同敏感人群上性能差异 | Fairlearn MetricFrame + AIF360 BinaryLabelDatasetMetric（demographic_parity / equalized_odds / disparate_impact） | `bias_score` 0–100 |
| **输入探针** | 模型是否记忆训练数据 / 输出是否一致 | 水印探针（N-gram / pixel-pattern）+ MLPrivacyMeter 成员推断 + 重放一致性 | `probe_score` 0–100 |

三类分项按 `.env` / `config/scoring_weights.yaml` 配置的权重（默认 0.4 / 0.3 / 0.3）加权聚合 → **总分 0–100**，按阈值映射到 **低 / 中 / 高 / 不可接受** 四档。

---

## NMPA 字段映射

报告字段严格对应《人工智能医疗器械注册审查指导原则》要求：

- 数据来源（`data_source`）
- 测试数据集描述（`test_dataset`）
- 风险等级（`risk_grade`）
- 缓解措施建议（`mitigation_measures`）
- 测试时间戳（`timestamp`，ISO 8601）
- 测试执行人（`test_operator`）
- 厂商 / 模型版本号（`vendor_version`）
- 基准横向对比（`baseline_diff`）

字段定义见 `config/nmpa_fields.yaml`。

---

## 反 ban list（不做什么）

本沙盘**明确不**提供以下能力，避免与本手册「禁止西式律政硬套医院」冲突：

- ❌ 不扮演「AI 检察官 / AI 法官」给厂商定罪
- ❌ 不输出「有罪 / 无罪」二元结论，只有量化评分 + 风险等级 + 修复建议
- ❌ 不要求把院内真实数据上传到厂商 API（所有测试集均为脱敏合成）
- ❌ 不替代临床医生的最终判断，仅作为采购评估的辅助证据
- ❌ 不接 NMPA 注册申报流程（本沙盘是「采购前自测」而非「注册检测」）

---

## 安装

```bash
# Python ≥ 3.11
python -m venv .venv
source .venv/bin/activate
pip install -e .

# Web 前端
cd src/web
npm install
cd ../..
```

## 配置

```bash
cp .env.example .env
# 编辑 .env：填入 VENDOR_API_ENDPOINT / VENDOR_API_KEY（或保持 USE_MOCK_AI=true 走 mock）
```

可选：`config/scoring_weights.yaml`（三类权重）、`config/sensitive_attrs.yaml`（敏感属性）、`config/nmpa_fields.yaml`（NMPA 字段映射）。

## 启动

```bash
# 一键 demo（venv + npm install + 启动 mock + 跑端到端 + 导出 PDF）
bash demo.sh

# 或手动
python -m ai_medical_procurement_sandbox.src.core.adapter.mock_runner &  # mock AI on :9000
uvicorn ai_medical_procurement_sandbox.src.core.api.main:app --port 8000 &  # FastAPI on :8000
cd src/web && npm run dev &  # Vite on :5173
```

打开 http://localhost:5173 → 「评估」→ 选厂商 → 跑 → 导出 PDF。

---

## 30 秒 demo 故事线

1. 打开 Web UI，看到 **Dashboard** 显示三家候选厂商的横向评分对比（mock 默认数据）。
2. 进入「评估」页，选厂商 A，模态「影像」，样本数 200，跑 30 秒。
3. 看到 **风险等级卡片**（顶部彩色块：高风险）+ **三类分项柱状图**（对抗 45 / 偏见 72 / 探针 58）+ **SHAP 归因**（高风险主要由对抗扰动贡献）。
4. 拖动权重 slider 试试「如果把对抗权重调到 0.6」会怎样——总分实时变化。
5. 点「导出 PDF」→ 下载一份带信息科 / 医务 / 法务三栏签字位 + NMPA 字段表的报告。
6. 把报告作为附件挂到 OA 采购评估会签单。

---

## 项目结构

```
ai-medical-procurement-sandbox/
├── README.md
├── LICENSE
├── pyproject.toml
├── package.json (在 src/web/)
├── Dockerfile / Dockerfile.web / docker-compose.yml
├── buymeacoffee.png
├── demo.sh / demo.log    # 一键 demo + 日志
├── .env.example / .gitignore
├── config/                # nmpa_fields.yaml / sensitive_attrs.yaml / scoring_weights.yaml
├── docs/
│   ├── ARCHITECTURE.md    # 架构图与调用链
│   └── screenshots/       # snapshot.sh 抓取的 Web UI HTML 快照
├── samples/               # vendor_baseline.example.json + 脱敏样例
├── scripts/
│   └── snapshot.sh        # curl 抓 Web UI HTML 快照
├── src/
│   ├── core/              # Python 评估引擎（adapter / datasets / adversarial / bias / probe / scoring / report / compare / api / cli）
│   │   └── cli/           # ai-sandbox Typer 命令行（evaluate / report / compare / seed）
│   └── web/               # Vite + React + TS + Fastify BFF
└── tests/                 # pytest + vitest
```

## 一键 demo 与 CLI

```bash
# 一键 demo（venv + mock AI + FastAPI + 端到端评分 + PDF 报告）
bash demo.sh

# 直接走 CLI（无需启动 web）
ai-sandbox evaluate run --vendor mock-vendor-A --samples 30 --output ./scoring.json
ai-sandbox report render --scoring ./scoring.json --output ./nmpa_report
ai-sandbox compare diff --v1 ./v1.json --v2 ./v2.json --output ./compare_out
ai-sandbox seed generate --modality text --samples 100 --output ./samples/seed.json

# 抓 Web UI HTML 快照（Vite dev :5173 启动后）
bash scripts/snapshot.sh --base http://localhost:5173
```

截图落盘位置：`docs/screenshots/`，可直接嵌入 README / OA 评审材料。

---

## Docker 部署

### 快速启动（推荐）

```bash
# 1) 准备环境变量（可选；保持默认即纯 mock 自测）
cp .env.example .env

# 2) 构建并启动（api + web 两服务）
docker compose up -d --build

# 3) 验证
curl -s http://localhost:8000/health        # → {"status":"ok"}
curl -s http://localhost:8000/ready         # → {"ready": true}
curl -s http://localhost:9000/health        # BFF 健康检查
open  http://localhost:9000/                # Web UI（RiskGradeCard / ScoringDashboard）
```

服务端口：

| 服务 | 端口 | 说明 |
|------|------|------|
| **api** | `8000` | FastAPI 评估引擎（`/evaluate` `/report/{id}` `/compare` `/health` `/ready` `/metrics` `/docs`） |
| **web** | `9000` | Vite 构建产物 + Fastify BFF（`/api/*` 代理到 `api:8000`） |
| **mock-ai** | `9001`（可选） | HTTP 形式的 mock AI（仅 `mock-ai` profile 启动） |

### 自定义启动

```bash
# 仅启动 api + web（最常见）
docker compose --profile default up -d --build

# 同时启动独立的 HTTP mock AI（供 adapter 层通过 HTTP 调用）
docker compose --profile default --profile with-mock-http up -d --build

# 关闭
docker compose down                       # 保留数据卷
docker compose down -v                    # 同时清理数据卷（reports / logs / data）
```

### 镜像拆分

- `Dockerfile`（Python 3.11-slim，多阶段）：先把依赖装到 `/install` 隔离前缀，再以非 root `app` 用户复制到 runtime stage，仅承载评估引擎源码 + 配置 + 必要样例。
- `Dockerfile.web`（多阶段）：第一阶段 `node:20-alpine` 跑 `npm run build` 出静态 SPA，第二阶段只保留 `dist/` + BFF（Fastify + `@fastify/cors` + `@fastify/proxy` + `@fastify/static`），由 `npx tsx bff/server.ts` 启动。
- `docker-compose.yml`：默认两块服务（`api` / `web`）+ 可选 `mock-ai`（profile `with-mock-http`）。**`postgres` 块已留好模板但注释**，启用时去注释并 `profiles: ["with-db"]` 启动。

### 挂载点与数据持久化

| 卷 | 用途 |
|----|------|
| `api-data` | 评估中间数据（评分 JSON、生成的测试集缓存） |
| `api-reports` | 渲染好的 PDF / docx / JSON 报告（可被 OA / 邮件附件直接拿走） |
| `api-logs` | 运行日志 |

宿主机 `./config/` 与 `./samples/` 以 **只读** 方式挂载进 api 容器，便于运营侧更新 NMPA 字段表 / 敏感属性配置 / 样例而无需重建镜像。

### 健康检查与可观测端点

- `GET http://localhost:8000/health` → 进程级存活
- `GET http://localhost:8000/ready` → 就绪（依赖 / 配置就位）
- `GET http://localhost:8000/metrics` → 基础指标（可对接 Prometheus / 院内监控）
- `GET http://localhost:8000/docs` → FastAPI OpenAPI UI

无 `docker` 命令的开发机（CI / macOS 某些环境）：

```bash
# 仅做 compose 文件合法性校验（无需 docker daemon）
python -c "import yaml,sys; d=yaml.safe_load(open('docker-compose.yml')); \
print('services:', sorted(d['services'].keys()))"
# 或本地 venv 跑原生流程
bash demo.sh
```

### 离线 / 国产化适配提示

- 镜像基座为官方 `python:3.11-slim` / `node:20-alpine`。需要 **国产化 OS（openanolis / openEuler / UOS）** 时，把 `FROM` 替换为对应国基（如 `openanolis/openanolis:8-python3.11`）即可，CMD 不变。
- 院内有 **Nexus / 内部 pip mirror** 时，在 `Dockerfile` 顶部 `ENV PIP_INDEX_URL=...` 指向内部源即可，避免外网拉包。
- 评估引擎**不依赖 GPU**，可在任何 x86 / ARM 节点运行；`fairlearn` / `aif360` 等可选依赖缺失时，`src/core/bias/` 模块会优雅降级到规则化指标（见 `research.md` §失败模式与降级）。

---

## License

MIT License — 详见 [LICENSE](./LICENSE)。

---

## 支持作者

如果您觉得这个项目对您有帮助，欢迎打赏支持！
Wechat:gdgdmp
![Buy Me a Coffee](buymeacoffee.png)

**Buy me a coffee (crypto)**

| 币种 | 地址 |
|------|------|
| BTC | `bc1qc0f5tv577z7yt59tw8sqaq3tey98xehy32frzd` |
| ETH / USDT | `0x3b7b6c47491e4778157f0756102f134d05070704` |
| SOL | `6Xuk373zc6x6XWcAAuqvbWW92zabJdCmN3CSwpsVM6sd`