// WeightSliders 测试：覆盖 8 个核心场景
//   1) 三滑块正确渲染 + 初始权重值（默认 0.4 / 0.3 / 0.3）
//   2) 拖动对抗扰动滑块 → onChange 触发 + 自动归一化 + sum = 1.0
//   3) autoNormalize=false → 不归一化 + sum ≠ 1.0 时显示警告色
//   4) 比例吸收法：b=c 时拖动 a → b 和 c 仍相等，比例保持
//   5) 实时重算分数（传入 subScores 时显示 live-score）
//   6) 恢复默认按钮 → 回到 0.4 / 0.3 / 0.3
//   7) 归一化按钮（sum ≠ 1.0 时出现）→ 修正 sum 到 1.0
//   8) disabled 状态：滑块不响应
import { describe, expect, it, vi } from 'vitest';
import { fireEvent, render, screen } from '@testing-library/react';
import { WeightSliders, rebalanceWeights } from './WeightSliders';
import { DEFAULT_WEIGHTS, type WeightConfig } from '../store';

const baseWeights: WeightConfig = {
  adversarial: 0.4,
  bias: 0.3,
  probe: 0.3,
};

describe('WeightSliders', () => {
  it('renders three sliders with correct labels and initial values', () => {
    render(<WeightSliders weights={baseWeights} onChange={() => {}} />);

    // 三个分项中文标签
    expect(screen.getByText('对抗扰动')).toBeInTheDocument();
    expect(screen.getByText('偏见切片')).toBeInTheDocument();
    expect(screen.getByText('探针风险')).toBeInTheDocument();

    // 三个滑块 testid
    expect(screen.getByTestId('slider-adversarial')).toBeInTheDocument();
    expect(screen.getByTestId('slider-bias')).toBeInTheDocument();
    expect(screen.getByTestId('slider-probe')).toBeInTheDocument();

    // 初始值百分比
    expect(screen.getByTestId('slider-value-adversarial').textContent).toBe('40%');
    expect(screen.getByTestId('slider-value-bias').textContent).toBe('30%');
    expect(screen.getByTestId('slider-value-probe').textContent).toBe('30%');

    // 滑块原生 value 属性
    expect((screen.getByTestId('slider-adversarial') as HTMLInputElement).value).toBe('0.4');
    expect((screen.getByTestId('slider-bias') as HTMLInputElement).value).toBe('0.3');

    // 权重和 = 1.000 显示绿色
    expect(screen.getByTestId('weight-sum').textContent).toBe('1.000');
    expect(screen.getByTestId('weight-sliders').getAttribute('data-sum-valid')).toBe('true');
  });

  it('changing a slider triggers onChange with rebalanced weights (sum=1.0)', () => {
    const onChange = vi.fn();
    render(<WeightSliders weights={baseWeights} onChange={onChange} />);

    // 把对抗扰动从 0.4 改到 0.6
    const advSlider = screen.getByTestId('slider-adversarial') as HTMLInputElement;
    fireEvent.change(advSlider, { target: { value: '0.6' } });

    // onChange 被调用一次
    expect(onChange).toHaveBeenCalledTimes(1);
    const next = onChange.mock.calls[0][0] as WeightConfig;

    // 比例吸收：bias=probe=0.3 → 各占剩余 0.4 的 50% = 0.2
    expect(next.adversarial).toBeCloseTo(0.6, 6);
    expect(next.bias).toBeCloseTo(0.2, 6);
    expect(next.probe).toBeCloseTo(0.2, 6);
    // sum = 1.0（容差）
    expect(next.adversarial + next.bias + next.probe).toBeCloseTo(1.0, 6);
  });

  it('autoNormalize=false keeps the original value and surfaces invalid-sum warning', () => {
    const onChange = vi.fn();
    render(
      <WeightSliders
        weights={baseWeights}
        onChange={onChange}
        autoNormalize={false}
      />,
    );

    // 不归一化：拖动对抗扰动到 0.7
    const advSlider = screen.getByTestId('slider-adversarial') as HTMLInputElement;
    fireEvent.change(advSlider, { target: { value: '0.7' } });

    // onChange 收到原值（不归一化）
    const next = onChange.mock.calls[0][0] as WeightConfig;
    expect(next.adversarial).toBeCloseTo(0.7, 6);
    expect(next.bias).toBeCloseTo(0.3, 6);
    expect(next.probe).toBeCloseTo(0.3, 6);
    // sum = 1.3 ≠ 1.0
    expect(next.adversarial + next.bias + next.probe).toBeCloseTo(1.3, 6);

    // 重渲染：组件接收新 weights 后，data-sum-valid 应为 false
    render(
      <WeightSliders
        weights={next}
        onChange={() => {}}
        autoNormalize={false}
      />,
    );
    expect(screen.getAllByTestId('weight-sliders')[1].getAttribute('data-sum-valid')).toBe(
      'false',
    );
  });

  it('rebalanceWeights preserves the ratio of the untouched pair', () => {
    // b:c = 2:1 → 拖动 a 后剩余应仍按 2:1 分给 b / c
    const start: WeightConfig = { adversarial: 0.2, bias: 0.5333, probe: 0.2667 };
    const out = rebalanceWeights(start, 'adversarial', 0.5);
    expect(out.adversarial).toBeCloseTo(0.5, 6);
    // b/c 比例 = 0.5333 / 0.2667 = 2
    const ratioBc = out.bias / out.probe;
    expect(ratioBc).toBeCloseTo(0.5333 / 0.2667, 4);
    expect(out.adversarial + out.bias + out.probe).toBeCloseTo(1.0, 6);

    // b=c 边界：b=c=0.3 → 拖动 a 后 b = c = (1 - newA) / 2
    const equal: WeightConfig = { adversarial: 0.4, bias: 0.3, probe: 0.3 };
    const eqOut = rebalanceWeights(equal, 'adversarial', 0.7);
    expect(eqOut.bias).toBeCloseTo(0.15, 6);
    expect(eqOut.probe).toBeCloseTo(0.15, 6);

    // b=c=0 退化路径：剩余平分
    const zero: WeightConfig = { adversarial: 1, bias: 0, probe: 0 };
    const zOut = rebalanceWeights(zero, 'adversarial', 0.5);
    expect(zOut.bias).toBeCloseTo(0.25, 6);
    expect(zOut.probe).toBeCloseTo(0.25, 6);
    expect(zOut.adversarial + zOut.bias + zOut.probe).toBeCloseTo(1.0, 6);

    // clamp 到 [0, 1]
    const clampHigh = rebalanceWeights(baseWeights, 'adversarial', 5);
    expect(clampHigh.adversarial).toBeCloseTo(1.0, 6);
    const clampLow = rebalanceWeights(baseWeights, 'adversarial', -5);
    expect(clampLow.adversarial).toBeCloseTo(0.0, 6);
  });

  it('shows live weighted score preview when subScores are provided', () => {
    render(
      <WeightSliders
        weights={baseWeights}
        onChange={() => {}}
        subScores={{ adversarial: 80, bias: 70, probe: 60 }}
      />,
    );

    // 80 * 0.4 + 70 * 0.3 + 60 * 0.3 = 32 + 21 + 18 = 71.0
    expect(screen.getByTestId('live-score').textContent).toBe('71.0');

    // 重新渲染改成 0.5/0.3/0.2 → 80*0.5 + 70*0.3 + 60*0.2 = 40+21+12 = 73.0
    render(
      <WeightSliders
        weights={{ adversarial: 0.5, bias: 0.3, probe: 0.2 }}
        onChange={() => {}}
        subScores={{ adversarial: 80, bias: 70, probe: 60 }}
      />,
    );
    expect(screen.getAllByTestId('live-score')[1].textContent).toBe('73.0');

    // 缺失子分项时显示 —
    render(
      <WeightSliders
        weights={baseWeights}
        onChange={() => {}}
        subScores={{ adversarial: null, bias: null, probe: null }}
      />,
    );
    expect(screen.getAllByTestId('live-score')[2].textContent).toBe('—');
  });

  it('reset button restores DEFAULT_WEIGHTS', () => {
    const onChange = vi.fn();
    render(
      <WeightSliders
        weights={{ adversarial: 0.7, bias: 0.2, probe: 0.1 }}
        onChange={onChange}
      />,
    );

    fireEvent.click(screen.getByTestId('reset-weights'));

    expect(onChange).toHaveBeenCalledTimes(1);
    const next = onChange.mock.calls[0][0] as WeightConfig;
    expect(next).toEqual(DEFAULT_WEIGHTS);
    expect(next.adversarial + next.bias + next.probe).toBeCloseTo(1.0, 6);
  });

  it('normalize button appears only when sum ≠ 1.0 and fixes the sum', () => {
    const onChange = vi.fn();
    // 初始 sum=1.0 → 不显示「归一化」按钮
    const { rerender } = render(
      <WeightSliders
        weights={baseWeights}
        onChange={onChange}
        autoNormalize={false}
      />,
    );
    expect(screen.queryByTestId('normalize-weights')).not.toBeInTheDocument();

    // 把权重改成 sum≠1.0
    const bad: WeightConfig = { adversarial: 0.5, bias: 0.3, probe: 0.3 };
    rerender(
      <WeightSliders
        weights={bad}
        onChange={onChange}
        autoNormalize={false}
      />,
    );
    const normBtn = screen.getByTestId('normalize-weights');
    expect(normBtn).toBeInTheDocument();

    fireEvent.click(normBtn);
    const next = onChange.mock.calls[0][0] as WeightConfig;
    // sum=1.1 → 归一化后比例保持，sum=1.0
    expect(next.adversarial + next.bias + next.probe).toBeCloseTo(1.0, 6);
    expect(next.adversarial / next.bias).toBeCloseTo(0.5 / 0.3, 4);
  });

  it('disabled state blocks slider interactions and reset', () => {
    const onChange = vi.fn();
    render(
      <WeightSliders weights={baseWeights} onChange={onChange} disabled={true} />,
    );

    // 拖动滑块（虽然 disabled 仍可触发 change 事件，但组件内 handleSlider 应早退）
    const advSlider = screen.getByTestId('slider-adversarial') as HTMLInputElement;
    fireEvent.change(advSlider, { target: { value: '0.9' } });
    expect(onChange).not.toHaveBeenCalled();

    // 点击 reset 也无效
    fireEvent.click(screen.getByTestId('reset-weights'));
    expect(onChange).not.toHaveBeenCalled();

    // 容器的 pointerEvents 应被禁用（用 style 校验）
    const container = screen.getByTestId('weight-sliders');
    expect(container.style.pointerEvents).toBe('none');
  });
});