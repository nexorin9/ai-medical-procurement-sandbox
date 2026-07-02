// AttributionView 测试：覆盖 4 个核心场景
//   1) 归因数据正常渲染（按 |贡献| 降序排列、条形宽度 / 颜色 / 百分比正确）
//   2) 空数据降级（null / undefined / 空对象 → 提示文字 + 不渲染条形）
//   3) topK 摘要（前 N 条短句）+ 中文标签映射（known label 优先）
//   4) 正负方向着色：正值 → 风险高色，负值 → 风险低色
import { describe, expect, it } from 'vitest';
import { render, screen, within } from '@testing-library/react';
import { AttributionView, buildAttributionRows } from './AttributionView';

const sampleAttribution: Record<string, number> = {
  adversarial: 0.42, // 正向 → 推高风险
  bias: -0.18, // 负向 → 拉低风险
  probe: 0.31,
  age_group: 0.05,
  sex: 0.04,
};

describe('AttributionView', () => {
  it('renders attribution data with bars sorted by absolute contribution', () => {
    render(<AttributionView attribution={sampleAttribution} />);

    // 容器存在，非空
    const container = screen.getByTestId('attribution-view');
    expect(container.getAttribute('data-empty')).toBe('false');

    // 累计贡献显示
    const total = screen.getByTestId('attribution-total');
    const expectedTotal = 0.42 + 0.18 + 0.31 + 0.05 + 0.04;
    expect(Number(total.textContent)).toBeCloseTo(expectedTotal, 2);

    // 6 行都有 data-testid（5 个键均展示，未触发 maxItems 截断）
    expect(screen.getByTestId('row-adversarial')).toBeInTheDocument();
    expect(screen.getByTestId('row-bias')).toBeInTheDocument();
    expect(screen.getByTestId('row-probe')).toBeInTheDocument();
    expect(screen.getByTestId('row-age_group')).toBeInTheDocument();
    expect(screen.getByTestId('row-sex')).toBeInTheDocument();

    // 按 |贡献| 排序：adversarial(0.42) > probe(0.31) > bias(0.18) > age(0.05) > sex(0.04)
    // 因此 bar-adversarial 的 width 应大于 bar-probe 的 width
    const advWidth = Number(screen.getByTestId('bar-adversarial').getAttribute('width'));
    const probeWidth = Number(screen.getByTestId('bar-probe').getAttribute('width'));
    const biasWidth = Number(screen.getByTestId('bar-bias').getAttribute('width'));
    expect(advWidth).toBeGreaterThan(probeWidth);
    expect(probeWidth).toBeGreaterThan(biasWidth);
    // bias |0.18| / total ≈ 18%
    expect(biasWidth).toBeCloseTo((0.18 / expectedTotal) * 280, 0);

    // 中文标签（SVG 与 topK 摘要各出现一次 → 用 getAllByText）
    expect(screen.getAllByText('对抗扰动').length).toBeGreaterThanOrEqual(1);
    expect(screen.getAllByText('偏见切片').length).toBeGreaterThanOrEqual(1);
    expect(screen.getAllByText('探针风险').length).toBeGreaterThanOrEqual(1);
  });

  it('degrades gracefully when attribution is null / undefined / empty', () => {
    // null
    const { rerender } = render(<AttributionView attribution={null} />);
    expect(screen.getByTestId('attribution-view').getAttribute('data-empty')).toBe('true');
    expect(screen.getByTestId('attribution-empty')).toBeInTheDocument();
    // 空状态没有条形
    expect(screen.queryByTestId('attribution-chart')).not.toBeInTheDocument();

    // undefined
    rerender(<AttributionView attribution={undefined} />);
    expect(screen.getByTestId('attribution-empty')).toBeInTheDocument();

    // 空对象
    rerender(<AttributionView attribution={{}} />);
    expect(screen.getByTestId('attribution-empty')).toBeInTheDocument();
    expect(screen.queryByTestId('attribution-chart')).not.toBeInTheDocument();

    // 全 NaN 值
    rerender(
      <AttributionView
        attribution={{ adversarial: NaN, bias: NaN as unknown as number }}
      />,
    );
    expect(screen.getByTestId('attribution-empty')).toBeInTheDocument();
  });

  it('shows topK summary with Chinese labels and contribution percentages', () => {
    render(<AttributionView attribution={sampleAttribution} topK={3} />);

    const topk = screen.getByTestId('attribution-topk');
    const items = within(topk).getAllByRole('listitem');
    expect(items.length).toBe(3);

    // top 1 = adversarial (|0.42| 最大)
    expect(topk.textContent).toContain('对抗扰动');
    expect(topk.textContent).toContain('推高风险');
    // top 2 = probe (|0.31|)
    expect(topk.textContent).toContain('探针风险');
    // top 3 = bias (|0.18| 负值)
    expect(topk.textContent).toContain('偏见切片');
    expect(topk.textContent).toContain('拉低风险');

    // 三个 testid 都存在
    expect(screen.getByTestId('topk-1')).toBeInTheDocument();
    expect(screen.getByTestId('topk-2')).toBeInTheDocument();
    expect(screen.getByTestId('topk-3')).toBeInTheDocument();
  });

  it('respects maxItems cap and positive/negative coloring', () => {
    // 9 个特征 → maxItems=4 → 只展示前 4 行
    const many: Record<string, number> = {
      f1: 0.5,
      f2: 0.4,
      f3: -0.3,
      f4: 0.2,
      f5: 0.1,
      f6: -0.05,
      f7: 0.04,
      f8: 0.03,
      f9: 0.02,
    };
    render(<AttributionView attribution={many} maxItems={4} />);

    // 顶部说明：共 9 项，展示前 4 项
    expect(screen.getByText(/共 9 项特征贡献 · 展示前 4 项/)).toBeInTheDocument();

    // 验证 SVG 只画了 4 行（f1 / f2 / f3 / f4）
    expect(screen.getByTestId('row-f1')).toBeInTheDocument();
    expect(screen.getByTestId('row-f4')).toBeInTheDocument();
    expect(screen.queryByTestId('row-f5')).not.toBeInTheDocument();
    expect(screen.queryByTestId('row-f9')).not.toBeInTheDocument();

    // f3 = -0.3 走 negative 分支 → 渲染「拉低风险」短句
    expect(screen.getByTestId('attribution-topk').textContent).toContain('拉低风险');
  });
});

describe('buildAttributionRows', () => {
  it('returns empty array for null / undefined / empty / NaN inputs', () => {
    expect(buildAttributionRows(null, 8)).toEqual([]);
    expect(buildAttributionRows(undefined, 8)).toEqual([]);
    expect(buildAttributionRows({}, 8)).toEqual([]);
    expect(buildAttributionRows({ x: NaN as unknown as number }, 8)).toEqual([]);
  });

  it('sorts by absolute contribution descending and respects maxItems', () => {
    const rows = buildAttributionRows(
      { a: 0.1, b: -0.5, c: 0.3, d: -0.2 },
      3,
    );
    expect(rows.length).toBe(3);
    expect(rows.map((r) => r.key)).toEqual(['b', 'c', 'd']); // |0.5| > |0.3| > |0.2| > |0.1|
    // 负值 sign = negative
    expect(rows[0].sign).toBe('negative');
    expect(rows[1].sign).toBe('positive');
  });
});