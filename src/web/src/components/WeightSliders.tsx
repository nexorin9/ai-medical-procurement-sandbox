// WeightSliders：三类基准（对抗扰动 / 偏见切片 / 探针风险）权重调整滑块。
// 实时重算：拖动任一滑块 → 自动归一化剩余两个 → 权重和稳定 = 1.0。
// 可选用 autoNormalize=false 仅留痕警告（用于演示 / 会签留底场景）。
import { useMemo } from 'react';
import {
  DEFAULT_WEIGHTS,
  type SubScores,
  type WeightConfig,
} from '../store';

export interface WeightSlidersProps {
  /** 当前权重（受控） */
  weights: WeightConfig;
  /** 权重变化回调（接收已归一化 / 或原始值，取决于 autoNormalize） */
  onChange: (next: WeightConfig) => void;
  /** 可选：传入子分项时，实时显示重算的加权总分（不修改 store） */
  subScores?: SubScores | null;
  /** 禁用态（运行评估中） */
  disabled?: boolean;
  /** true（默认）= 拖动后自动归一化；false = 保留原值，仅在 UI 警告权重和越界 */
  autoNormalize?: boolean;
  /** 显示「恢复默认」按钮（默认 true） */
  showReset?: boolean;
}

const KEY_LABEL: Record<keyof WeightConfig, string> = {
  adversarial: '对抗扰动',
  bias: '偏见切片',
  probe: '探针风险',
};

const KEY_DESC: Record<keyof WeightConfig, string> = {
  adversarial: 'FGSM/PGD/医疗扰动下的稳健性权重',
  bias: '敏感属性分组的公平性权重',
  probe: '水印 / 成员推断 / 重复回放权重',
};

/** 比例吸收法：a 改为 newA，把 (oldA - newA) 的差按 b 与 c 的原比例吸收到 b / c。
 *  保证 b/c 比例不变 + 三个权重和 = 1.0。
 *  边界：b=c=0 时退化为 b=c=(1-newA)/2。 */
export function rebalanceWeights(
  prev: WeightConfig,
  changedKey: keyof WeightConfig,
  newValue: number,
): WeightConfig {
  const clamped = Math.max(0, Math.min(1, newValue));
  const others = (Object.keys(prev) as (keyof WeightConfig)[]).filter(
    (k) => k !== changedKey,
  );
  const [k1, k2] = others;
  const remaining = 1 - clamped;
  const sumOthers = prev[k1] + prev[k2];
  let next1: number;
  let next2: number;
  if (sumOthers <= 1e-9) {
    next1 = remaining / 2;
    next2 = remaining / 2;
  } else {
    next1 = (prev[k1] / sumOthers) * remaining;
    next2 = (prev[k2] / sumOthers) * remaining;
  }
  return {
    [changedKey]: clamped,
    [k1]: next1,
    [k2]: next2,
  } as unknown as WeightConfig;
}

/** 校验权重和容差 */
const SUM_TOL = 1e-6;

function formatPct(v: number): string {
  return `${(v * 100).toFixed(0)}%`;
}

function formatScore(v: number | null): string {
  if (v === null || v === undefined || Number.isNaN(v)) return '—';
  return v.toFixed(1);
}

function sumOf(w: WeightConfig): number {
  return w.adversarial + w.bias + w.probe;
}

export function WeightSliders({
  weights,
  onChange,
  subScores,
  disabled = false,
  autoNormalize = true,
  showReset = true,
}: WeightSlidersProps) {
  const sum = sumOf(weights);
  const sumValid = Math.abs(sum - 1) < SUM_TOL;

  // 实时重算加权总分（用于 preview；store 内的 score 不变）
  const liveScore = useMemo(() => {
    if (!subScores) return null;
    const a = subScores.adversarial;
    const b = subScores.bias;
    const p = subScores.probe;
    const valid = [a, b, p].every(
      (x) => x !== null && x !== undefined && !Number.isNaN(x),
    );
    if (!valid) return null;
    return (
      (a as number) * weights.adversarial +
      (b as number) * weights.bias +
      (p as number) * weights.probe
    );
  }, [subScores, weights]);

  const handleSlider = (key: keyof WeightConfig, value: number) => {
    if (disabled) return;
    const next = autoNormalize
      ? rebalanceWeights(weights, key, value)
      : { ...weights, [key]: value };
    onChange(next);
  };

  const handleReset = () => {
    if (disabled) return;
    onChange({ ...DEFAULT_WEIGHTS });
  };

  const handleNormalize = () => {
    if (disabled) return;
    const total = sum;
    if (total <= 0) {
      onChange({ ...DEFAULT_WEIGHTS });
      return;
    }
    onChange({
      adversarial: weights.adversarial / total,
      bias: weights.bias / total,
      probe: weights.probe / total,
    });
  };

  return (
    <div
      data-testid="weight-sliders"
      data-sum-valid={sumValid ? 'true' : 'false'}
      data-auto-normalize={autoNormalize ? 'true' : 'false'}
      style={{
        background: 'var(--bg-card)',
        border: '1px solid var(--border)',
        borderRadius: 'var(--radius-card)',
        boxShadow: 'var(--shadow-card)',
        padding: '20px 24px',
        opacity: disabled ? 0.6 : 1,
        pointerEvents: disabled ? 'none' : 'auto',
      }}
    >
      <div
        style={{
          display: 'flex',
          alignItems: 'baseline',
          justifyContent: 'space-between',
          marginBottom: 12,
        }}
      >
        <div>
          <div style={{ fontSize: 15, fontWeight: 600 }}>权重调整</div>
          <div style={{ fontSize: 12, color: 'var(--fg-muted)', marginTop: 2 }}>
            拖动滑块后自动归一化（权重和 = 1.0）
          </div>
        </div>
        <div style={{ display: 'flex', alignItems: 'center', gap: 10 }}>
          <div style={{ fontSize: 12, color: 'var(--fg-muted)' }}>
            权重和 ={' '}
            <span
              data-testid="weight-sum"
              style={{
                fontFamily: 'var(--font-mono)',
                color: sumValid ? 'var(--grade-low)' : 'var(--grade-high)',
                fontWeight: 600,
              }}
            >
              {sum.toFixed(3)}
            </span>
          </div>
          {showReset && (
            <button
              type="button"
              data-testid="reset-weights"
              onClick={handleReset}
              style={{
                fontSize: 11,
                padding: '4px 10px',
                border: '1px solid var(--border)',
                borderRadius: 4,
                background: 'var(--bg-elevated)',
                color: 'var(--fg-secondary)',
                cursor: 'pointer',
              }}
            >
              恢复默认
            </button>
          )}
          {!sumValid && (
            <button
              type="button"
              data-testid="normalize-weights"
              onClick={handleNormalize}
              style={{
                fontSize: 11,
                padding: '4px 10px',
                border: '1px solid var(--grade-high)',
                borderRadius: 4,
                background: 'var(--bg-elevated)',
                color: 'var(--grade-high)',
                cursor: 'pointer',
              }}
            >
              归一化
            </button>
          )}
        </div>
      </div>

      {/* 三个滑块 */}
      <div
        style={{
          display: 'grid',
          gridTemplateColumns: 'repeat(3, minmax(0, 1fr))',
          gap: 18,
        }}
      >
        {(Object.keys(KEY_LABEL) as (keyof WeightConfig)[]).map((k) => (
          <div key={k} data-testid={`slider-row-${k}`}>
            <div
              style={{
                display: 'flex',
                justifyContent: 'space-between',
                alignItems: 'baseline',
                marginBottom: 6,
              }}
            >
              <span style={{ fontSize: 13, fontWeight: 600, color: 'var(--fg-primary)' }}>
                {KEY_LABEL[k]}
              </span>
              <span
                data-testid={`slider-value-${k}`}
                style={{
                  fontFamily: 'var(--font-mono)',
                  fontSize: 13,
                  color: 'var(--fg-secondary)',
                }}
              >
                {formatPct(weights[k])}
              </span>
            </div>
            <input
              data-testid={`slider-${k}`}
              type="range"
              min={0}
              max={1}
              step={0.01}
              value={weights[k]}
              onChange={(e) => handleSlider(k, Number(e.target.value))}
              aria-label={`${KEY_LABEL[k]} 权重`}
              style={{ width: '100%', accentColor: 'var(--grade-low)' }}
            />
            <div style={{ fontSize: 11, color: 'var(--fg-muted)', marginTop: 4 }}>
              {KEY_DESC[k]}
            </div>
          </div>
        ))}
      </div>

      {/* 实时重算预览（仅在传入 subScores 时显示） */}
      {subScores !== undefined && (
        <div
          data-testid="live-preview"
          style={{
            marginTop: 18,
            paddingTop: 14,
            borderTop: '1px dashed var(--border)',
            display: 'flex',
            alignItems: 'baseline',
            justifyContent: 'space-between',
            fontSize: 13,
          }}
        >
          <div style={{ color: 'var(--fg-muted)' }}>
            实时加权总分（按当前权重 × 子分项）
          </div>
          <div style={{ display: 'flex', alignItems: 'baseline', gap: 8 }}>
            <span
              data-testid="live-score"
              style={{
                fontFamily: 'var(--font-mono)',
                fontSize: 22,
                fontWeight: 700,
                color: 'var(--fg-primary)',
              }}
            >
              {formatScore(liveScore)}
            </span>
            <span style={{ fontSize: 12, color: 'var(--fg-muted)' }}>/ 100</span>
          </div>
        </div>
      )}
    </div>
  );
}