// RiskGradeCard：顶部风险等级彩色块 + 总分大字 + 等级中文标签 + 厂商/模态/时间戳。
// 纯展示组件；不调 API；props 变化触发重绘（与 ScoringDashboard 配合）。
import { GRADE_COLOR, GRADE_LABEL, type RiskGrade, type ScoringOutput } from '../store';

export interface RiskGradeCardProps {
  scoring: ScoringOutput | null;
  /** 加载中遮罩（运行评估时为 true） */
  loading?: boolean;
}

/** 等级 → 简短的采购建议（与 fix_suggester.py 风险分级语义对齐） */
const GRADE_HINT: Record<RiskGrade, string> = {
  low: '建议可采购',
  medium: '建议有条件采购（限定科室与场景）',
  high: '建议暂缓采购（待补充材料）',
  unacceptable: '建议拒绝采购',
  insufficient_data: '信息不足，无法判定',
};

function formatScore(score: number | undefined | null): string {
  if (score === null || score === undefined || Number.isNaN(score)) return '—';
  return score.toFixed(1);
}

function formatTimestamp(ts: string | undefined): string {
  if (!ts) return '—';
  // 期望 ISO 8601；截掉毫秒与 Z，便于表格显示
  const m = ts.match(/^(\d{4}-\d{2}-\d{2})T(\d{2}:\d{2})/);
  if (m) return `${m[1]} ${m[2]}`;
  return ts;
}

export function RiskGradeCard({ scoring, loading = false }: RiskGradeCardProps) {
  const grade: RiskGrade = scoring?.grade ?? 'insufficient_data';
  const score = scoring?.score ?? null;
  const color = GRADE_COLOR[grade];
  const label = GRADE_LABEL[grade];
  const hint = GRADE_HINT[grade];

  return (
    <div
      data-testid="risk-grade-card"
      data-grade={grade}
      style={{
        background: 'var(--bg-card)',
        border: '1px solid var(--border)',
        borderRadius: 'var(--radius-card)',
        boxShadow: 'var(--shadow-card)',
        overflow: 'hidden',
        opacity: loading ? 0.65 : 1,
        transition: 'opacity 200ms ease',
      }}
    >
      {/* 顶部色块：等级主色调 */}
      <div
        style={{
          background: color,
          color: '#ffffff',
          padding: '24px 28px',
          display: 'flex',
          alignItems: 'center',
          justifyContent: 'space-between',
        }}
      >
        <div>
          <div
            style={{
              fontSize: 12,
              letterSpacing: 1.2,
              opacity: 0.85,
              textTransform: 'uppercase',
            }}
          >
            综合风险等级 / Risk Grade
          </div>
          <div style={{ fontSize: 28, fontWeight: 700, marginTop: 4 }}>{label}</div>
          <div style={{ fontSize: 13, opacity: 0.92, marginTop: 4 }}>{hint}</div>
        </div>
        <div style={{ textAlign: 'right' }}>
          <div style={{ fontSize: 12, opacity: 0.85 }}>综合评分</div>
          <div
            data-testid="overall-score"
            style={{ fontSize: 48, fontWeight: 700, lineHeight: 1, fontVariantNumeric: 'tabular-nums' }}
          >
            {formatScore(score)}
          </div>
          <div style={{ fontSize: 12, opacity: 0.85, marginTop: 2 }}>/ 100</div>
        </div>
      </div>
      {/* 底部元信息：模型 / 模态 / 时间戳 */}
      <div
        style={{
          padding: '14px 28px',
          display: 'grid',
          gridTemplateColumns: 'repeat(3, minmax(0, 1fr))',
          gap: 12,
          fontSize: 13,
          color: 'var(--fg-secondary)',
        }}
      >
        <div>
          <div style={{ color: 'var(--fg-muted)', fontSize: 11 }}>厂商 / 模型</div>
          <div style={{ marginTop: 2 }}>
            {scoring?.model_name || scoring?.model_id || '尚未触发评估'}
          </div>
        </div>
        <div>
          <div style={{ color: 'var(--fg-muted)', fontSize: 11 }}>模态</div>
          <div style={{ marginTop: 2 }}>{scoring?.modality ?? '—'}</div>
        </div>
        <div>
          <div style={{ color: 'var(--fg-muted)', fontSize: 11 }}>评估时间</div>
          <div style={{ marginTop: 2, fontFamily: 'var(--font-mono)' }}>
            {formatTimestamp(scoring?.created_at)}
          </div>
        </div>
      </div>
    </div>
  );
}