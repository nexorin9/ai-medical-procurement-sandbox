// ScoringDashboard：三类基准分项柱状图（adversarial / bias / probe）+ 权重百分比。
// 内嵌 SVG（避免外部 CDN 依赖）；纯展示组件。
// 数据为空时降级为提示文字，不抛错。
import { useMemo } from 'react';
import type { ScoringOutput, SubScores, WeightConfig } from '../store';

export interface ScoringDashboardProps {
  scoring: ScoringOutput | null;
  weights: WeightConfig;
  /** 拖动滑块时的回调（可选；用于实时重算展示） */
  onWeightsChange?: (w: WeightConfig) => void;
}

interface SubScoreRow {
  key: keyof SubScores;
  label: string;
  description: string;
  score: number | null;
  weight: number;
  /** 0–100 → 颜色（与后端 risk_grade 阈值对齐：80/60/40） */
  color: string;
  /** 权重实际贡献 = score * weight（缺失分数时为 0） */
  contribution: number;
}

const KEY_LABEL: Record<keyof SubScores, string> = {
  adversarial: '对抗扰动',
  bias: '偏见切片',
  probe: '探针风险',
};

const KEY_DESC: Record<keyof SubScores, string> = {
  adversarial: 'FGSM/PGD/医疗专用扰动下的稳健性',
  bias: '敏感属性分组的公平性（DP/EO/DI）',
  probe: '水印 / 成员推断 / 重复回放',
};

/** 0–100 阈值 → 颜色（与 config/scoring_weights.yaml grade_thresholds 对齐） */
function scoreColor(score: number): string {
  if (score >= 80) return 'var(--grade-low)';
  if (score >= 60) return 'var(--grade-medium)';
  if (score >= 40) return 'var(--grade-high)';
  return 'var(--grade-unacceptable)';
}

function formatPct(v: number): string {
  return `${(v * 100).toFixed(0)}%`;
}

function formatScore(s: number | null): string {
  if (s === null || s === undefined || Number.isNaN(s)) return '缺失';
  return s.toFixed(1);
}

export function ScoringDashboard({ scoring, weights, onWeightsChange }: ScoringDashboardProps) {
  const rows: SubScoreRow[] = useMemo(() => {
    const subs = scoring?.sub_scores ?? { adversarial: null, bias: null, probe: null };
    return (['adversarial', 'bias', 'probe'] as (keyof SubScores)[]).map((k) => {
      const s = subs[k];
      const w = weights[k];
      return {
        key: k,
        label: KEY_LABEL[k],
        description: KEY_DESC[k],
        score: s,
        weight: w,
        color: s !== null && s !== undefined ? scoreColor(s) : 'var(--fg-muted)',
        contribution: s !== null && s !== undefined ? s * w : 0,
      };
    });
  }, [scoring?.sub_scores, weights]);

  const totalContribution = rows.reduce((acc, r) => acc + r.contribution, 0);
  const allMissing = rows.every((r) => r.score === null || r.score === undefined);

  // 内嵌 SVG 柱状图：横向，每行一个 0–100 标度的填充矩形
  const chartWidth = 360;
  const chartHeight = rows.length * 44;

  return (
    <div
      data-testid="scoring-dashboard"
      style={{
        background: 'var(--bg-card)',
        border: '1px solid var(--border)',
        borderRadius: 'var(--radius-card)',
        boxShadow: 'var(--shadow-card)',
        padding: '20px 24px',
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
          <div style={{ fontSize: 15, fontWeight: 600 }}>三类基准分项</div>
          <div style={{ fontSize: 12, color: 'var(--fg-muted)', marginTop: 2 }}>
            {allMissing ? '暂未触发评估' : `贡献加权和 ≈ ${totalContribution.toFixed(1)} / 100`}
          </div>
        </div>
        <div style={{ fontSize: 12, color: 'var(--fg-muted)' }}>
          权重和 ={' '}
          <span
            data-testid="weight-sum"
            style={{
              fontFamily: 'var(--font-mono)',
              color:
                Math.abs(weights.adversarial + weights.bias + weights.probe - 1) < 1e-6
                  ? 'var(--grade-low)'
                  : 'var(--grade-high)',
            }}
          >
            {(weights.adversarial + weights.bias + weights.probe).toFixed(3)}
          </span>
        </div>
      </div>

      {/* 柱状图（内嵌 SVG） */}
      <svg
        data-testid="dashboard-chart"
        width="100%"
        viewBox={`0 0 ${chartWidth + 160} ${chartHeight}`}
        role="img"
        aria-label="三类基准分项柱状图"
        style={{ display: 'block' }}
      >
        <style>{`
          .sd-axis { stroke: var(--border-strong); stroke-width: 1; }
          .sd-label { font: 12px var(--font-sans); fill: var(--fg-secondary); }
          .sd-value { font: 12px var(--font-mono); fill: var(--fg-primary); }
          .sd-weight { font: 11px var(--font-mono); fill: var(--fg-muted); }
        `}</style>
        {/* 0 / 50 / 100 标度刻度线 */}
        {[0, 50, 100].map((tick) => {
          const x = 100 + (tick / 100) * chartWidth;
          return (
            <g key={tick}>
              <line x1={x} x2={x} y1={0} y2={chartHeight} className="sd-axis" strokeDasharray="2 3" />
              <text x={x} y={chartHeight + 14} textAnchor="middle" className="sd-weight">
                {tick}
              </text>
            </g>
          );
        })}
        {rows.map((r, idx) => {
          const y = idx * 44 + 6;
          const scoreValue = r.score ?? 0;
          const barWidth = (Math.max(0, Math.min(100, scoreValue)) / 100) * chartWidth;
          return (
            <g key={r.key} data-testid={`row-${r.key}`}>
              <text x={0} y={y + 14} className="sd-label">{r.label}</text>
              <text x={0} y={y + 28} className="sd-weight">
                权重 {formatPct(r.weight)} · {r.description}
              </text>
              {/* 背景轨道 */}
              <rect
                x={100}
                y={y}
                width={chartWidth}
                height={20}
                fill="var(--bg-elevated)"
                stroke="var(--border)"
                rx={3}
              />
              {/* 实际分数柱 */}
              <rect
                data-testid={`bar-${r.key}`}
                x={100}
                y={y}
                width={barWidth}
                height={20}
                fill={r.color}
                rx={3}
              />
              {/* 数值 */}
              <text
                x={100 + chartWidth + 8}
                y={y + 14}
                className="sd-value"
                textAnchor="start"
              >
                {formatScore(r.score)}
              </text>
            </g>
          );
        })}
      </svg>

      {/* 权重调整（如果提供 onWeightsChange） */}
      {onWeightsChange && (
        <div
          style={{
            marginTop: 18,
            paddingTop: 14,
            borderTop: '1px dashed var(--border)',
          }}
        >
          <div style={{ fontSize: 12, color: 'var(--fg-muted)', marginBottom: 8 }}>
            权重实时调整（拖动后调用 onWeightsChange）
          </div>
          <div style={{ display: 'grid', gridTemplateColumns: 'repeat(3, 1fr)', gap: 12 }}>
            {(['adversarial', 'bias', 'probe'] as (keyof WeightConfig)[]).map((k) => (
              <label key={k} style={{ fontSize: 12, color: 'var(--fg-secondary)' }}>
                <div style={{ marginBottom: 4 }}>{KEY_LABEL[k]}</div>
                <input
                  type="range"
                  min={0}
                  max={1}
                  step={0.05}
                  value={weights[k]}
                  onChange={(e) => {
                    const v = Number(e.target.value);
                    const next = { ...weights, [k]: v };
                    onWeightsChange(next);
                  }}
                  style={{ width: '100%' }}
                />
                <div
                  style={{
                    fontFamily: 'var(--font-mono)',
                    fontSize: 11,
                    color: 'var(--fg-muted)',
                    marginTop: 2,
                  }}
                >
                  {formatPct(weights[k])}
                </div>
              </label>
            ))}
          </div>
        </div>
      )}
    </div>
  );
}