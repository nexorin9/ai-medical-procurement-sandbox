// AttributionView：SHAP / Integrated Gradients 归因视图。
// 接受归因字典 {feature_name: contribution_value} → 渲染：
//   1) 内嵌 SVG 横向条形图（按 |贡献| 降序，最多 maxItems 条）
//   2) 文字说明：前 top_k 条「风险来自何处」短句
// 数据为空时降级为提示文字，不抛错；纯展示组件。
import { useMemo } from 'react';

/** 归因字典（与 store.ts 中 ScoringOutput.attribution 类型一致） */
export type AttributionMap = Record<string, number> | null | undefined;

export interface AttributionViewProps {
  /** SHAP/IG 输出：feature → 贡献分（绝对值越大影响越大） */
  attribution?: AttributionMap;
  /** 顶部展示多少条「风险来源」短句（默认 3） */
  topK?: number;
  /** 条形图最多展示多少项（默认 8，避免溢出） */
  maxItems?: number;
  /** 标题 */
  title?: string;
}

interface Row {
  key: string;
  name: string;
  value: number;
  abs: number;
  /** 归一化占比（绝对值） */
  pct: number;
  /** 正负方向（用于着色） */
  sign: 'positive' | 'negative' | 'neutral';
}

/** 阈值：绝对值小于此视为「中性」不单独着色 */
const NEUTRAL_EPS = 1e-9;

/** 中文标签映射：常见 feature 名 → 中文 + 简释 */
const KNOWN_LABEL: Record<string, { label: string; description: string }> = {
  adversarial: { label: '对抗扰动', description: 'FGSM / PGD / 医疗专用扰动' },
  bias: { label: '偏见切片', description: '敏感属性分组的公平性差距' },
  probe: { label: '探针风险', description: '水印 / 成员推断 / 重复回放' },
  age_group: { label: '年龄段', description: '年龄分组对评分的影响' },
  sex: { label: '性别', description: '性别对评分的影响' },
  comorbidity_cluster: { label: '基础病分群', description: '合并症聚类对评分的影响' },
};

function labelFor(key: string): { label: string; description: string } {
  if (KNOWN_LABEL[key]) return KNOWN_LABEL[key];
  return { label: key, description: '特征归因项' };
}

/** 把归因字典转为排序后的行；输入为 null/空时返回空数组 */
export function buildAttributionRows(
  attribution: AttributionMap,
  maxItems: number,
): Row[] {
  if (!attribution) return [];
  const entries = Object.entries(attribution).filter(
    ([, v]) => v !== null && v !== undefined && !Number.isNaN(v),
  );
  if (entries.length === 0) return [];

  const totalAbs = entries.reduce((acc, [, v]) => acc + Math.abs(Number(v)), 0);

  const rows: Row[] = entries.map(([k, v]) => {
    const num = Number(v);
    const abs = Math.abs(num);
    let sign: Row['sign'] = 'neutral';
    if (abs > NEUTRAL_EPS) sign = num > 0 ? 'positive' : 'negative';
    return {
      key: k,
      name: k,
      value: num,
      abs,
      pct: totalAbs > 0 ? abs / totalAbs : 0,
      sign,
    };
  });

  rows.sort((a, b) => b.abs - a.abs);
  return rows.slice(0, Math.max(0, maxItems));
}

/** 给归一化条形图按 sign 着色 */
function barColor(sign: Row['sign']): string {
  if (sign === 'positive') return 'var(--grade-high)'; // 正向贡献 → 偏红（风险升高）
  if (sign === 'negative') return 'var(--grade-low)'; // 负向贡献 → 偏绿（风险降低）
  return 'var(--fg-muted)';
}

function formatValue(v: number): string {
  if (Math.abs(v) >= 100) return v.toFixed(1);
  if (Math.abs(v) >= 10) return v.toFixed(2);
  if (Math.abs(v) >= 1) return v.toFixed(3);
  return v.toFixed(4);
}

function formatPct(v: number): string {
  return `${(v * 100).toFixed(1)}%`;
}

export function AttributionView({
  attribution,
  topK = 3,
  maxItems = 8,
  title = '风险来源 · SHAP / IG 归因',
}: AttributionViewProps) {
  const rows = useMemo(
    () => buildAttributionRows(attribution, maxItems),
    [attribution, maxItems],
  );

  const empty = rows.length === 0;
  const totalAbs = rows.reduce((acc, r) => acc + r.abs, 0);

  // 条形图尺寸（与 ScoringDashboard 风格一致）
  const labelWidth = 140;
  const chartWidth = 280;
  const rowHeight = 28;
  const chartHeight = rows.length * rowHeight;

  // 顶部风险来源短句（前 topK 条）
  const topRows = rows.slice(0, Math.min(topK, rows.length));

  return (
    <div
      data-testid="attribution-view"
      data-empty={empty ? 'true' : 'false'}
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
          <div style={{ fontSize: 15, fontWeight: 600 }}>{title}</div>
          <div style={{ fontSize: 12, color: 'var(--fg-muted)', marginTop: 2 }}>
            {empty
              ? '暂无归因数据（请先运行评估）'
              : `共 ${Object.keys(attribution ?? {}).length} 项特征贡献 · 展示前 ${rows.length} 项`}
          </div>
        </div>
        {!empty && (
          <div style={{ fontSize: 12, color: 'var(--fg-muted)' }}>
            累计 |贡献| ={' '}
            <span
              data-testid="attribution-total"
              style={{
                fontFamily: 'var(--font-mono)',
                color: 'var(--fg-primary)',
              }}
            >
              {formatValue(totalAbs)}
            </span>
          </div>
        )}
      </div>

      {/* 空状态降级：占位提示 */}
      {empty && (
        <div
          data-testid="attribution-empty"
          style={{
            padding: '24px 12px',
            textAlign: 'center',
            color: 'var(--fg-muted)',
            fontSize: 13,
            background: 'var(--bg-elevated)',
            border: '1px dashed var(--border)',
            borderRadius: 'var(--radius-card)',
          }}
        >
          归因数据缺失。可能原因：评分尚未完成 / 评估引擎走 fallback 路径 /
          测试集过小被边界用例拦截。
        </div>
      )}

      {/* 条形图（内嵌 SVG，按 |贡献| 降序） */}
      {!empty && (
        <svg
          data-testid="attribution-chart"
          width="100%"
          viewBox={`0 0 ${labelWidth + chartWidth + 80} ${chartHeight}`}
          role="img"
          aria-label="特征归因条形图"
          style={{ display: 'block' }}
        >
          <style>{`
            .av-axis { stroke: var(--border-strong); stroke-width: 1; }
            .av-label { font: 12px var(--font-sans); fill: var(--fg-secondary); }
            .av-desc { font: 10px var(--font-sans); fill: var(--fg-muted); }
            .av-value { font: 12px var(--font-mono); fill: var(--fg-primary); }
            .av-pct { font: 11px var(--font-mono); fill: var(--fg-secondary); }
          `}</style>
          {/* 0% / 50% / 100% 标度刻度线 */}
          {[0, 0.5, 1].map((tick) => {
            const x = labelWidth + tick * chartWidth;
            return (
              <g key={tick}>
                <line
                  x1={x}
                  x2={x}
                  y1={0}
                  y2={chartHeight}
                  className="av-axis"
                  strokeDasharray="2 3"
                />
                <text
                  x={x}
                  y={chartHeight + 14}
                  textAnchor="middle"
                  className="av-pct"
                >
                  {formatPct(tick)}
                </text>
              </g>
            );
          })}
          {rows.map((r, idx) => {
            const y = idx * rowHeight + 4;
            const barWidth = r.pct * chartWidth;
            const { label, description } = labelFor(r.name);
            return (
              <g key={r.key} data-testid={`row-${r.key}`}>
                <text x={0} y={y + 12} className="av-label">
                  {label}
                </text>
                <text x={0} y={y + 24} className="av-desc">
                  {description}
                </text>
                {/* 背景轨道 */}
                <rect
                  x={labelWidth}
                  y={y}
                  width={chartWidth}
                  height={rowHeight - 8}
                  fill="var(--bg-elevated)"
                  stroke="var(--border)"
                  rx={3}
                />
                {/* 实际归因柱 */}
                <rect
                  data-testid={`bar-${r.key}`}
                  x={labelWidth}
                  y={y}
                  width={barWidth}
                  height={rowHeight - 8}
                  fill={barColor(r.sign)}
                  rx={3}
                />
                {/* 数值 */}
                <text
                  x={labelWidth + chartWidth + 8}
                  y={y + 12}
                  className="av-value"
                  textAnchor="start"
                >
                  {formatValue(r.value)}
                </text>
                <text
                  x={labelWidth + chartWidth + 8}
                  y={y + 24}
                  className="av-pct"
                  textAnchor="start"
                >
                  {formatPct(r.pct)}
                </text>
              </g>
            );
          })}
        </svg>
      )}

      {/* 顶部风险来源短句（按 |贡献| 排序） */}
      {!empty && topRows.length > 0 && (
        <div
          data-testid="attribution-topk"
          style={{
            marginTop: 16,
            paddingTop: 14,
            borderTop: '1px dashed var(--border)',
          }}
        >
          <div
            style={{
              fontSize: 12,
              color: 'var(--fg-muted)',
              marginBottom: 8,
              letterSpacing: 0.4,
            }}
          >
            「风险来自何处」摘要（top {topRows.length}）
          </div>
          <ol
            style={{
              margin: 0,
              paddingLeft: 18,
              fontSize: 13,
              lineHeight: 1.7,
              color: 'var(--fg-secondary)',
            }}
          >
            {topRows.map((r, idx) => {
              const { label } = labelFor(r.name);
              return (
                <li key={r.key} data-testid={`topk-${idx + 1}`}>
                  <span style={{ fontWeight: 600, color: 'var(--fg-primary)' }}>
                    {label}
                  </span>
                  {' 贡献 '}
                  <span
                    style={{
                      fontFamily: 'var(--font-mono)',
                      color: barColor(r.sign),
                    }}
                  >
                    {formatPct(r.pct)}
                  </span>
                  {'（归因值 '}
                  <span style={{ fontFamily: 'var(--font-mono)' }}>
                    {formatValue(r.value)}
                  </span>
                  {r.sign === 'positive' ? ' · 推高风险' : r.sign === 'negative' ? ' · 拉低风险' : ''}
                  {'）'}
                </li>
              );
            })}
          </ol>
        </div>
      )}
    </div>
  );
}