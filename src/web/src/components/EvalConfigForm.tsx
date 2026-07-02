// EvalConfigForm：评估运行配置表单
// 字段：厂商名称 / 厂商端点 / API Key（密码输入 + 显隐切换） / 是否使用 mock AI
//       / 模态（imaging / text / timeseries） / 样本数 / 敏感属性分布 / 操作员
// 提交触发 onSubmit(cfg) → 给 /run 页面或 FastAPI BFF 调 /api/evaluate 用。
// 边界：
//   - 样本数 1–500 范围校验；模态必选；端点非空（mock 模式下可选）
//   - 敏感属性分布：每个 weight ∈ [0, 1]；总和 > 0（与 config/sensitive_attrs.yaml 字段对齐）
//   - API Key 在切到 password 时不写入 DOM attribute（避免 devtools 缓存）
import { useState } from 'react';
import type { VendorConfig } from '../store';

export type Modality = VendorConfig['modality'];

/** 三种模态选项（与 config/sensitive_attrs.yaml 字段对齐） */
export const MODALITY_OPTIONS: ReadonlyArray<{ value: Modality; label: string }> = [
  { value: 'text', label: '文本（医嘱 / 病程 / 检验报告）' },
  { value: 'imaging', label: '影像（胸部 X 线 / CT / 病理）' },
  { value: 'timeseries', label: '时序（ICU 生命体征）' },
  { value: 'mixed', label: '混合（系统自动选模态）' },
];

/** 敏感属性 → 字段映射（与 config/sensitive_attrs.yaml 三键一致） */
export const SENSITIVE_ATTR_KEYS = ['age_group', 'sex', 'comorbidity_cluster'] as const;
export type SensitiveAttrKey = (typeof SENSITIVE_ATTR_KEYS)[number];

/** 样本数上下界 */
export const SAMPLE_SIZE_MIN = 1;
export const SAMPLE_SIZE_MAX = 500;

export interface EvalConfigFormProps {
  initial?: Partial<VendorConfig>;
  /** 提交回调（已校验通过的 cfg） */
  onSubmit?: (cfg: VendorConfig) => void;
  /** 取消/重置 */
  onReset?: () => void;
  /** 提交按钮文案，默认「触发评估」 */
  submitLabel?: string;
  /** 表单只读（防误操作） */
  disabled?: boolean;
}

// 注意：useState 的初始化函数签名是 () => T，所以 fillDefaults 在组件中
// 调用时总会传入 initial（可能为 undefined）。这里做一个显式类型上界，避免
// 「strict mode 下未提供 initial」的常见误用。

/** 与 store.ts 中 VendorConfig.sensitive_distribution 默认值一致 */
const DEFAULT_DISTRIBUTION: Record<SensitiveAttrKey, number> = {
  age_group: 0.3,
  sex: 0.3,
  comorbidity_cluster: 0.4,
};

/** 校验：返回 {ok: bool, errors: Record<path, msg>} */
function validateConfig(cfg: VendorConfig): { ok: boolean; errors: Record<string, string> } {
  const errors: Record<string, string> = {};

  if (!cfg.vendor_name.trim()) {
    errors['vendor_name'] = '请填写厂商名称';
  }
  if (!cfg.use_mock_ai && !cfg.vendor_endpoint.trim()) {
    errors['vendor_endpoint'] = '使用真实 API 时，端点不能为空';
  }
  if (!cfg.use_mock_ai && !cfg.vendor_api_key.trim()) {
    errors['vendor_api_key'] = '使用真实 API 时，请填写 API Key';
  }
  if (cfg.sample_size < SAMPLE_SIZE_MIN || cfg.sample_size > SAMPLE_SIZE_MAX) {
    errors['sample_size'] = `样本数需在 ${SAMPLE_SIZE_MIN}–${SAMPLE_SIZE_MAX} 之间`;
  }
  for (const k of SENSITIVE_ATTR_KEYS) {
    const v = cfg.sensitive_distribution[k] ?? 0;
    if (Number.isNaN(v) || v < 0 || v > 1) {
      errors[`sensitive_distribution.${k}`] = `${k} 权重需 ∈ [0, 1]`;
    }
  }
  const distSum = SENSITIVE_ATTR_KEYS.reduce(
    (acc, k) => acc + (cfg.sensitive_distribution[k] ?? 0),
    0,
  );
  if (distSum <= 0) {
    errors['sensitive_distribution'] = '敏感属性分布总和必须 > 0';
  }
  return { ok: Object.keys(errors).length === 0, errors };
}

/** 把 Partial 合并成完整的 VendorConfig，未提供的字段用默认值 */
function fillDefaults(p: Partial<VendorConfig> | undefined): VendorConfig {
  const safe = p ?? {};
  return {
    vendor_name: safe.vendor_name ?? '',
    vendor_endpoint: safe.vendor_endpoint ?? '',
    vendor_api_key: safe.vendor_api_key ?? '',
    use_mock_ai: safe.use_mock_ai ?? true,
    modality: safe.modality ?? 'text',
    sample_size: safe.sample_size ?? 100,
    sensitive_distribution: {
      ...DEFAULT_DISTRIBUTION,
      ...(safe.sensitive_distribution ?? {}),
    },
    test_operator: safe.test_operator ?? '',
  };
}

const cardStyle = {
  background: 'var(--bg-card)',
  border: '1px solid var(--border)',
  borderRadius: 'var(--radius-card)',
  boxShadow: 'var(--shadow-card)',
  padding: '20px 24px',
} as const;

const fieldLabelStyle = {
  display: 'block',
  fontSize: 13,
  fontWeight: 500,
  color: 'var(--fg-secondary)',
  marginBottom: 4,
} as const;

const fieldErrorStyle = {
  fontSize: 11,
  color: 'var(--grade-unacceptable)',
  marginTop: 4,
} as const;

const inputStyle: React.CSSProperties = {
  width: '100%',
  padding: '8px 10px',
  border: '1px solid var(--border-strong)',
  borderRadius: 'var(--radius-input)',
  background: 'var(--bg-card)',
  color: 'var(--fg-primary)',
};

export function EvalConfigForm({
  initial,
  onSubmit,
  onReset,
  submitLabel = '触发评估',
  disabled = false,
}: EvalConfigFormProps) {
  const [cfg, setCfg] = useState<VendorConfig>(() => fillDefaults(initial));
  const [errors, setErrors] = useState<Record<string, string>>({});
  const [showApiKey, setShowApiKey] = useState(false);
  const [submitting, setSubmitting] = useState(false);

  const update = (patch: Partial<VendorConfig>) => {
    setCfg((prev) => ({ ...prev, ...patch }));
  };

  const updateDist = (k: SensitiveAttrKey, v: number) => {
    setCfg((prev) => ({
      ...prev,
      sensitive_distribution: { ...prev.sensitive_distribution, [k]: v },
    }));
  };

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    const result = validateConfig(cfg);
    setErrors(result.errors);
    if (!result.ok) return;
    setSubmitting(true);
    try {
      // 父级有同步或异步提交函数；这里 try/finally 保证 submitting 状态回收
      await Promise.resolve(onSubmit?.(cfg));
    } finally {
      setSubmitting(false);
    }
  };

  const handleReset = () => {
    setCfg(fillDefaults(initial));
    setErrors({});
    setShowApiKey(false);
    onReset?.();
  };

  return (
    <form
      data-testid="eval-config-form"
      onSubmit={handleSubmit}
      style={cardStyle}
      aria-label="评估运行配置"
    >
      <div style={{ marginBottom: 16 }}>
        <div style={{ fontSize: 15, fontWeight: 600 }}>评估运行配置</div>
        <div style={{ fontSize: 12, color: 'var(--fg-muted)', marginTop: 2 }}>
          配置厂商信息、模态与敏感属性分布，触发三类基准（对抗 / 偏见 / 探针）
        </div>
      </div>

      {/* 厂商基本信息 */}
      <fieldset style={{ border: 'none', padding: 0, margin: 0 }}>
        <legend style={{ fontSize: 13, fontWeight: 600, marginBottom: 8 }}>
          厂商信息
        </legend>
        <div
          style={{
            display: 'grid',
            gridTemplateColumns: '1fr 1fr',
            gap: 14,
          }}
        >
          <div>
            <label htmlFor="vendor_name" style={fieldLabelStyle}>
              厂商名称 <span style={{ color: 'var(--grade-unacceptable)' }}>*</span>
            </label>
            <input
              id="vendor_name"
              data-testid="vendor_name"
              type="text"
              value={cfg.vendor_name}
              disabled={disabled}
              placeholder="例：示例医疗 AI 厂商"
              onChange={(e) => update({ vendor_name: e.target.value })}
              style={inputStyle}
            />
            {errors['vendor_name'] && <div style={fieldErrorStyle}>{errors['vendor_name']}</div>}
          </div>
          <div>
            <label htmlFor="vendor_endpoint" style={fieldLabelStyle}>
              厂商 API 端点
              {!cfg.use_mock_ai && (
                <span style={{ color: 'var(--grade-unacceptable)' }}> *</span>
              )}
            </label>
            <input
              id="vendor_endpoint"
              data-testid="vendor_endpoint"
              type="url"
              value={cfg.vendor_endpoint}
              disabled={disabled || cfg.use_mock_ai}
              placeholder={
                cfg.use_mock_ai
                  ? '使用 mock AI 时可留空'
                  : 'https://api.vendor.com/v1/chat/completions'
              }
              onChange={(e) => update({ vendor_endpoint: e.target.value })}
              style={inputStyle}
            />
            {errors['vendor_endpoint'] && (
              <div style={fieldErrorStyle}>{errors['vendor_endpoint']}</div>
            )}
          </div>
        </div>

        <div style={{ marginTop: 14 }}>
          <label htmlFor="vendor_api_key" style={fieldLabelStyle}>
            API Key
            {!cfg.use_mock_ai && (
              <span style={{ color: 'var(--grade-unacceptable)' }}> *</span>
            )}
          </label>
          <div style={{ display: 'flex', gap: 8, alignItems: 'center' }}>
            <input
              id="vendor_api_key"
              data-testid="vendor_api_key"
              type={showApiKey ? 'text' : 'password'}
              value={cfg.vendor_api_key}
              disabled={disabled || cfg.use_mock_ai}
              placeholder={
                cfg.use_mock_ai ? '使用 mock AI 时可留空' : 'sk-xxx… (BFF 内部使用，不上传日志)'
              }
              onChange={(e) => update({ vendor_api_key: e.target.value })}
              style={{ ...inputStyle, flex: 1 }}
              autoComplete="off"
              spellCheck={false}
            />
            <button
              type="button"
              data-testid="toggle-api-key"
              disabled={disabled || cfg.use_mock_ai}
              onClick={() => setShowApiKey((v) => !v)}
              style={{
                padding: '8px 12px',
                border: '1px solid var(--border-strong)',
                borderRadius: 'var(--radius-input)',
                background: 'var(--bg-elevated)',
                color: 'var(--fg-primary)',
              }}
            >
              {showApiKey ? '隐藏' : '显示'}
            </button>
          </div>
          {errors['vendor_api_key'] && (
            <div style={fieldErrorStyle}>{errors['vendor_api_key']}</div>
          )}
        </div>

        <label
          style={{
            display: 'inline-flex',
            alignItems: 'center',
            gap: 8,
            marginTop: 14,
            fontSize: 13,
            color: 'var(--fg-secondary)',
            cursor: disabled ? 'not-allowed' : 'pointer',
          }}
        >
          <input
            data-testid="use_mock_ai"
            type="checkbox"
            checked={cfg.use_mock_ai}
            disabled={disabled}
            onChange={(e) => update({ use_mock_ai: e.target.checked })}
            style={{ width: 16, height: 16 }}
          />
          使用 Mock AI（本地 :9000，无需密钥；规避真实厂商限流）
        </label>
      </fieldset>

      {/* 模态与样本数 */}
      <fieldset style={{ border: 'none', padding: 0, margin: '18px 0 0' }}>
        <legend style={{ fontSize: 13, fontWeight: 600, marginBottom: 8 }}>
          评估模态 & 样本数
        </legend>
        <div
          style={{
            display: 'grid',
            gridTemplateColumns: '2fr 1fr',
            gap: 14,
          }}
        >
          <div>
            <label htmlFor="modality" style={fieldLabelStyle}>
              模态 <span style={{ color: 'var(--grade-unacceptable)' }}>*</span>
            </label>
            <select
              id="modality"
              data-testid="modality"
              value={cfg.modality}
              disabled={disabled}
              onChange={(e) => update({ modality: e.target.value as Modality })}
              style={inputStyle}
            >
              {MODALITY_OPTIONS.map((opt) => (
                <option key={opt.value} value={opt.value}>
                  {opt.label}
                </option>
              ))}
            </select>
          </div>
          <div>
            <label htmlFor="sample_size" style={fieldLabelStyle}>
              样本数 <span style={{ color: 'var(--grade-unacceptable)' }}>*</span>
            </label>
            <input
              id="sample_size"
              data-testid="sample_size"
              type="number"
              min={SAMPLE_SIZE_MIN}
              max={SAMPLE_SIZE_MAX}
              step={1}
              value={cfg.sample_size}
              disabled={disabled}
              onChange={(e) => update({ sample_size: Number(e.target.value) })}
              style={inputStyle}
            />
            <div style={{ fontSize: 11, color: 'var(--fg-muted)', marginTop: 4 }}>
              范围 {SAMPLE_SIZE_MIN}–{SAMPLE_SIZE_MAX}
            </div>
            {errors['sample_size'] && (
              <div style={fieldErrorStyle}>{errors['sample_size']}</div>
            )}
          </div>
        </div>
      </fieldset>

      {/* 敏感属性分布 */}
      <fieldset style={{ border: 'none', padding: 0, margin: '18px 0 0' }}>
        <legend style={{ fontSize: 13, fontWeight: 600, marginBottom: 8 }}>
          敏感属性分布权重
        </legend>
        <div
          style={{
            display: 'grid',
            gridTemplateColumns: 'repeat(3, 1fr)',
            gap: 14,
          }}
        >
          {SENSITIVE_ATTR_KEYS.map((k) => (
            <div key={k}>
              <label htmlFor={`dist-${k}`} style={fieldLabelStyle}>
                {k}
              </label>
              <input
                id={`dist-${k}`}
                data-testid={`dist-${k}`}
                type="number"
                min={0}
                max={1}
                step={0.05}
                value={cfg.sensitive_distribution[k] ?? 0}
                disabled={disabled}
                onChange={(e) => updateDist(k, Number(e.target.value))}
                style={inputStyle}
              />
              {errors[`sensitive_distribution.${k}`] && (
                <div style={fieldErrorStyle}>
                  {errors[`sensitive_distribution.${k}`]}
                </div>
              )}
            </div>
          ))}
        </div>
        {errors['sensitive_distribution'] && (
          <div style={fieldErrorStyle}>{errors['sensitive_distribution']}</div>
        )}
      </fieldset>

      {/* 操作员 */}
      <fieldset style={{ border: 'none', padding: 0, margin: '18px 0 0' }}>
        <legend style={{ fontSize: 13, fontWeight: 600, marginBottom: 8 }}>
          审计信息
        </legend>
        <label htmlFor="test_operator" style={fieldLabelStyle}>
          测试人 / 操作员
        </label>
        <input
          id="test_operator"
          data-testid="test_operator"
          type="text"
          value={cfg.test_operator}
          disabled={disabled}
          placeholder="例：信息科-王工（NMPA 报告签字位留白绑定）"
          onChange={(e) => update({ test_operator: e.target.value })}
          style={inputStyle}
        />
      </fieldset>

      {/* 操作按钮 */}
      <div
        style={{
          display: 'flex',
          alignItems: 'center',
          gap: 12,
          marginTop: 22,
          paddingTop: 16,
          borderTop: '1px dashed var(--border)',
        }}
      >
        <button
          type="submit"
          data-testid="submit-eval"
          disabled={disabled || submitting}
          style={{
            padding: '10px 22px',
            background: 'var(--accent)',
            color: '#fff',
            border: 'none',
            borderRadius: 'var(--radius-input)',
            fontWeight: 600,
          }}
        >
          {submitting ? '提交中…' : submitLabel}
        </button>
        <button
          type="button"
          data-testid="reset-eval"
          disabled={disabled || submitting}
          onClick={handleReset}
          style={{
            padding: '10px 18px',
            background: 'var(--bg-elevated)',
            color: 'var(--fg-primary)',
            border: '1px solid var(--border-strong)',
            borderRadius: 'var(--radius-input)',
          }}
        >
          重置
        </button>
        <div style={{ flex: 1 }} />
        <span style={{ fontSize: 11, color: 'var(--fg-muted)' }}>
          数据将按 NMPA《人工智能医疗器械注册审查指导原则》字段映射后归档
        </span>
      </div>
    </form>
  );
}

export default EvalConfigForm;
