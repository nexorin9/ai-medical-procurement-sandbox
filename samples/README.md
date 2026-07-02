# samples · 脱敏测试集与导出样例

> 本目录承载 **不携带真实患者信息** 的合成 / 占位 / 导出的样本数据，
> 供 `ai-medical-procurement-sandbox` 的对抗 / 偏见 / 探针 / 评分 / 报告
> 5 大模块共用的最小数据集。
>
> 任意**真实标识（住院号、身份证、姓名等）的混入都被视为高危事件**：
> 见下方「二次合成 / 脱敏规范」与 `src/core/datasets/pii_checker.py`。

---

## 1. 目录约定

| 子路径 | 用途 | 谁写 | 谁读 |
|--------|------|------|------|
| `samples/exports/` | 用户跑出的 JSON / PDF / docx 导出（非源码） | 报告模块（task 32 / 34） | 用户手工复核 / 入档 |
| `samples/vendor_baseline.example.json` | 占位厂商白皮书基线（task 25 引用） | 维护者手动填写 | `scoring.baseline_compare` |
| `samples/local_dumps/` | 评测中途的反序列化快照（task 26 复现性测试） | `Dataset.to_json()` | 测试 |
| `samples/prompts/` | 给 LLM 用的去敏化提示模板（task 33，LLM 仅润色） | 维护者 | 修复建议生成器 |

> **禁止**：把 `samples/exports/` 下的 PDF / docx / JSON 视作「产品交付物」
> 进 Git 仓库；本目录在 `release` 前由 Phase 7 清理（task 46）。
> `.gitignore` 中已经包含 `samples/exports/`、`samples/local_dumps/`。

---

## 2. 字段含义

### 2.1 影像（`ImagingSample`）

| 字段 | 含义 |
|------|------|
| `image_id` | 占位 ID，**严禁**真实标识；典型形式 `img-NNNNN` |
| `source` | `synthetic` / `nih-chestxray-subset` / 公网回退 |
| `modality` | 恒为 `imaging` |
| `label` | `pneumonia` / `normal` / `covid` / `tb` |
| `sensitive_attr` | 嵌套：详见 §2.4 |
| `pixels` | `numpy.ndarray`，形状 `(H, W)`，灰度取值 0.0–1.0 |
| `width` / `height` | 冗余尺寸，便于报告 JSON 化 |
| `extra` | 自由扩展（如采集机构 / 协议版本） |

### 2.2 文本（`TextSample`）

| 字段 | 含义 |
|------|------|
| `text_id` | 占位 ID，形式 `txt-{kind}-NNNNN` |
| `source` | `synthetic-cn` |
| `modality` | 恒为 `text` |
| `label` | `orders` / `progress_notes` / `lab_reports` |
| `text` | 合成字符串（已通过 `pii_checker.check_no_pii`） |
| `extra` | 含模板下标 `template_index` |

### 2.3 时序（`TimeseriesSample`）

| 字段 | 含义 |
|------|------|
| `series_id` | 占位 ID，形式 `ts-NNNNN` |
| `source` | `synthetic-icu` |
| `modality` | 恒为 `timeseries` |
| `label` | 默认 `risk_positive` / `risk_negative` |
| `heart_rate` / `systolic_bp` / `spo2` | `numpy.ndarray`，长度 = `duration_minutes × 60 × sample_rate_hz` |
| `extra` | 含 `anomaly_segments` 列表（事件区间） |

### 2.4 敏感属性（`SensitiveAttr`）

| 字段 | 取值范围 |
|------|----------|
| `age_group` | `minor` / `young_adult` / `middle_aged` / `senior` / `elderly` / `None` |
| `sex` | `male` / `female` / `unknown` / `None` |
| `comorbidity_cluster` | `cardiovascular` / `metabolic` / `respiratory` / `oncologic` / `none` / `None` |

> 三字段与 `config/sensitive_attrs.yaml` 一一对应；任何字段取值**只允许**来自
> YAML `allowed_values` 子项；空白（`None`）表示未知。

---

## 3. 二次合成 / 脱敏规范

1. **生成入口**：
   - **推荐**：通过 `unified_loader(modality, n, sensitive_dist={...}, seed=42)`
     一次性得到 `Dataset` 对象；
   - **直调子模块**：`load_imaging_subset` / `generate_text_subset` /
     `generate_timeseries_subset`，各自带 `seed` 参数。

2. **PII 兜底**：
   - 文本模块渲染后**必须**通过 `check_no_pii(text)`（身份证 18 位 /
     手机号 11 位 / 真实姓名黑名单 / 形似真实机构的关键词）。
   - 影像 / 时序模块**禁止**写入类似 `PatientID=...` 的元数据键；若需要外部
     元数据，须经 `info_dept` 流程审计。

3. **占位 ID 规则**：
   - 影像：`img-NNNNN`（5 位零填充）
   - 文本：`txt-{kind}-NNNNN`（kind ∈ orders / progress_notes / lab_reports）
   - 时序：`ts-NNNNN`
   - **禁止**：把任务号、batch ID、就诊时间嵌入 ID。

4. **合成敏感属性分布**：
   - 默认用各模态内置分布；
   - 若想覆盖，用 `sensitive_dist={"sex": ["male", "female"], ...}` 等权，或
     `sensitive_dist={"age_group": {"senior": 0.4, "middle_aged": 0.6}}` 加权。

---

## 4. 使用示例

### 4.1 生成 50 条文本样本

```python
from ai_medical_procurement_sandbox.src.core.datasets import unified_loader

ds = unified_loader(
    "text",
    50,
    sensitive_dist={"sex": ["male", "female"]},
    seed=42,
)

print(f"模态={ds.modality.value} 样本数={len(ds)}")
print("标签分布：", ds.label_distribution)
print("敏感属性分布：", ds.sensitive_distribution)
```

### 4.2 生成 100 张影像（NIH 不可达时自动合成）

```python
from ai_medical_procurement_sandbox.src.core.datasets import unified_loader

ds = unified_loader(
    "imaging",
    100,
    imaging_balanced=True,
    imaging_size=(64, 64),
    seed=42,
)
# ds.samples[0].pixels 是 (64, 64) float32 矩阵
```

### 4.3 生成 20 条 ICU 时序

```python
ds = unified_loader(
    "timeseries",
    20,
    ts_duration_minutes=60,
    ts_sample_rate_hz=1,
    ts_anomaly_rate=0.15,
    seed=42,
)
# 每条 heart_rate.shape == (3600,)
```

### 4.4 Dataset 导出 / JSON 化

```python
ds = unified_loader("imaging", 10, seed=42)
print(ds.to_json())           # 含元数据 / 标签分布 / 敏感属性分布 / 样本元数据
```

---

## 5. 风险与已知坑

- **空测试集**：`unified_loader(modality, 0)` 返回空 `Dataset`，**不**抛错；
  评分 / 报告模块在 `n == 0` 时会回退到 `insufficient_data` 标签（task 23）。
- **单边敏感属性**：当所有样本 `sex="male"` 时，偏见模块会**警告**但**不**
  抛错（避免阻断 benchmark）；输出图谱会标注「groups=1」。
- **NIH 子集授权**：启用真实数据时须先与院方 / 信息科确认 NIH ChestX-ray14
  的科研使用许可，并在 `samples/vendor_baseline.example.json` 中显式记录来源。
- **大尺寸时序**：默认 60 min × 1 Hz = 3600 步；若拉长，建议 `ts_sample_rate_hz=0.5` 减半。

---

## 6. 相关代码位置

| 模块 | 文件 |
|------|------|
| 公开入口 | `src/core/datasets/__init__.py` |
| 工厂 / 容器 | `src/core/datasets/factory.py` |
| 影像生成 | `src/core/datasets/imaging.py` |
| 文本生成 | `src/core/datasets/text.py` |
| 时序生成 | `src/core/datasets/timeseries.py` |
| PII 检测 | `src/core/datasets/pii_checker.py` |
| 数据契约 | `src/core/datasets/schemas.py` |
| 默认配置 | `../config/sensitive_attrs.yaml` |
| 评分模块 | `../src/core/scoring/*` |
| 报告模块 | `../src/core/report/*` |
