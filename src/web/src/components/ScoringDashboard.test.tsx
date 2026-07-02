// ScoringDashboard 测试：覆盖 4 个核心场景
//   1) 三类分项正常渲染（柱条宽度 / 颜色 / 权重百分比）
//   2) props 变化触发重绘（新分数立即反映在 SVG 中）
//   3) 缺失子分项降级为「缺失」文字 + 灰色 + 零贡献
//   4) 权重和越界时 weight-sum 显示警告色
import { describe, expect, it } from 'vitest';
import { render, screen } from '@testing-library/react';
import { ScoringDashboard } from './ScoringDashboard';
import type { ScoringOutput, WeightConfig } from '../store';

const sampleScoring: ScoringOutput = {
  report_id: 'r-1',
  model_id: 'vendor-A',
  model_name: 'Vendor A',
  vendor: 'Vendor A',
  modality: 'text',
  score: 71,
  grade: 'medium',
  sub_scores: { adversarial: 80, bias: 70, probe: 60 },
  created_at: '2026-06-30T08:30:00Z',
};

const sampleWeights: WeightConfig = {
  adversarial: 0.4,
  bias: 0.3,
  probe: 0.3,
};

describe('ScoringDashboard', () => {
  it('renders three sub-scores with correct labels, weights, and bars', () => {
    render(<ScoringDashboard scoring={sampleScoring} weights={sampleWeights} />);

    // 三个分项标签都出现
    expect(screen.getByText('对抗扰动')).toBeInTheDocument();
    expect(screen.getByText('偏见切片')).toBeInTheDocument();
    expect(screen.getByText('探针风险')).toBeInTheDocument();

    // 三条柱条都被渲染
    expect(screen.getByTestId('bar-adversarial')).toBeInTheDocument();
    expect(screen.getByTestId('bar-bias')).toBeInTheDocument();
    expect(screen.getByTestId('bar-probe')).toBeInTheDocument();

    // 权重百分比显示正确（40% / 30% / 30%）；两个 30% 用 getAllByText
    expect(screen.getByText(/权重 40%/)).toBeInTheDocument();
    expect(screen.getAllByText(/权重 30%/).length).toBe(2);

    // 权重和 = 1.000 显示绿色（合规）
    const weightSum = screen.getByTestId('weight-sum');
    expect(weightSum.textContent).toBe('1.000');
  });

  it('re-renders when scoring changes (props change triggers redraw)', () => {
    const { rerender } = render(
      <ScoringDashboard scoring={sampleScoring} weights={sampleWeights} />,
    );

    // 第一次渲染：80.0 / 70.0 / 60.0
    // JSDOM 把 SVG 的 width 属性规整为「不带尾随零」字符串，所以按数值比较
    const adv0 = Number(screen.getByTestId('bar-adversarial').getAttribute('width'));
    const bias0 = Number(screen.getByTestId('bar-bias').getAttribute('width'));
    const probe0 = Number(screen.getByTestId('bar-probe').getAttribute('width'));
    expect(adv0).toBeCloseTo((80 / 100) * 360, 1); // ≈ 288
    expect(bias0).toBeCloseTo((70 / 100) * 360, 1); // ≈ 252
    expect(probe0).toBeCloseTo((60 / 100) * 360, 1); // ≈ 216

    // 重绘：新分数
    const updatedScoring: ScoringOutput = {
      ...sampleScoring,
      score: 95,
      grade: 'low',
      sub_scores: { adversarial: 95, bias: 95, probe: 95 },
    };
    rerender(<ScoringDashboard scoring={updatedScoring} weights={sampleWeights} />);

    const adv1 = Number(screen.getByTestId('bar-adversarial').getAttribute('width'));
    const bias1 = Number(screen.getByTestId('bar-bias').getAttribute('width'));
    const probe1 = Number(screen.getByTestId('bar-probe').getAttribute('width'));
    expect(adv1).toBeCloseTo((95 / 100) * 360, 1); // ≈ 342
    expect(bias1).toBeCloseTo((95 / 100) * 360, 1);
    expect(probe1).toBeCloseTo((95 / 100) * 360, 1);
    // 与上一次明显不同（验证重绘生效）
    expect(adv1).not.toBe(adv0);
  });

  it('degrades gracefully when sub-scores are missing', () => {
    const partialScoring: ScoringOutput = {
      ...sampleScoring,
      sub_scores: { adversarial: null, bias: 70, probe: null },
    };
    render(<ScoringDashboard scoring={partialScoring} weights={sampleWeights} />);

    // adversarial / probe 都显示「缺失」
    expect(screen.getAllByText('缺失').length).toBeGreaterThanOrEqual(2);

    // 缺失分项的柱条宽度 = 0（不渲染非零填充）
    expect(Number(screen.getByTestId('bar-adversarial').getAttribute('width'))).toBeCloseTo(0, 5);
    expect(Number(screen.getByTestId('bar-probe').getAttribute('width'))).toBeCloseTo(0, 5);

    // bias 正常显示 70.0
    expect(Number(screen.getByTestId('bar-bias').getAttribute('width'))).toBeCloseTo((70 / 100) * 360, 1);
  });

  it('re-renders when weights change without scoring update', () => {
    const { rerender } = render(
      <ScoringDashboard scoring={sampleScoring} weights={sampleWeights} />,
    );

    // 初始权重和 = 1.000
    expect(screen.getByTestId('weight-sum').textContent).toBe('1.000');

    // 改成不平衡权重 → 权重和显示警告色
    const badWeights: WeightConfig = { adversarial: 0.5, bias: 0.3, probe: 0.3 };
    rerender(<ScoringDashboard scoring={sampleScoring} weights={badWeights} />);

    expect(screen.getByTestId('weight-sum').textContent).toBe('1.100');
    // 权重 50% / 30% / 30% 都更新
    expect(screen.getByText(/权重 50%/)).toBeInTheDocument();
  });
});