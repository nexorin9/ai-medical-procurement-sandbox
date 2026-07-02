// EvalConfigForm 测试：覆盖 9 个核心场景
//   1) 默认渲染：5 个分区 + 提交/重置按钮
//   2) Mock AI 开关：默认 true；关掉后端点/API Key 变 enabled
//   3) API Key 显隐切换：type 在 password ↔ text 之间切换
//   4) 样本数超出 [1,500] 范围 → 校验提示 + onSubmit 不触发
//   5) 端点为空 + use_mock_ai=false → 显示 "API 端点不能为空" 错误
//   6) API Key 留空 + use_mock_ai=false → 显示 "请填写 API Key" 错误
//   7) 敏感属性分布：任一 weight ∈ [0,1] 边界 + 总和 > 0 校验
//   8) 提交成功 → onSubmit 收到完整的 VendorConfig
//   9) 重置按钮 → 回到 initial 指定（或默认）值
import { afterEach, describe, expect, it, vi } from 'vitest';
import { cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react';
import {
  EvalConfigForm,
  MODALITY_OPTIONS,
  SENSITIVE_ATTR_KEYS,
  SAMPLE_SIZE_MAX,
  SAMPLE_SIZE_MIN,
} from './EvalConfigForm';
import { DEFAULT_VENDOR_CONFIG, type VendorConfig } from '../store';

afterEach(() => {
  vi.restoreAllMocks();
});

describe('EvalConfigForm', () => {
  it('renders default fields, sections, and action buttons', () => {
    render(<EvalConfigForm />);

    expect(screen.getByTestId('eval-config-form')).toBeInTheDocument();
    // 厂商信息字段
    expect(screen.getByTestId('vendor_name')).toBeInTheDocument();
    expect(screen.getByTestId('vendor_endpoint')).toBeInTheDocument();
    expect(screen.getByTestId('vendor_api_key')).toBeInTheDocument();
    expect(screen.getByTestId('use_mock_ai')).toBeChecked();
    // 模态 + 样本数
    expect(screen.getByTestId('modality')).toBeInTheDocument();
    expect(screen.getByTestId('sample_size')).toBeInTheDocument();
    // 敏感属性三键
    for (const k of SENSITIVE_ATTR_KEYS) {
      expect(screen.getByTestId(`dist-${k}`)).toBeInTheDocument();
    }
    expect(screen.getByTestId('test_operator')).toBeInTheDocument();
    // 操作按钮
    expect(screen.getByTestId('submit-eval')).toBeInTheDocument();
    expect(screen.getByTestId('reset-eval')).toBeInTheDocument();

    // 模态下拉含 4 个选项（含 mixed）
    expect(MODALITY_OPTIONS).toHaveLength(4);
  });

  it('disables endpoint + API key when use_mock_ai is on, enables them when toggled off', () => {
    render(<EvalConfigForm />);

    // 默认 mock on → 端点 + API Key disabled
    expect((screen.getByTestId('vendor_endpoint') as HTMLInputElement).disabled).toBe(true);
    expect((screen.getByTestId('vendor_api_key') as HTMLInputElement).disabled).toBe(true);

    // 关掉 mock
    fireEvent.click(screen.getByTestId('use_mock_ai'));

    expect((screen.getByTestId('vendor_endpoint') as HTMLInputElement).disabled).toBe(false);
    expect((screen.getByTestId('vendor_api_key') as HTMLInputElement).disabled).toBe(false);
  });

  it('toggles API Key visibility between password and text', () => {
    render(
      <EvalConfigForm
        initial={{ vendor_api_key: 'sk-test', use_mock_ai: false }}
      />,
    );

    const keyInput = screen.getByTestId('vendor_api_key') as HTMLInputElement;
    expect(keyInput.type).toBe('password');

    fireEvent.click(screen.getByTestId('toggle-api-key'));
    expect(keyInput.type).toBe('text');

    fireEvent.click(screen.getByTestId('toggle-api-key'));
    expect(keyInput.type).toBe('password');
  });

  it('blocks submit with sample_size out of range and shows inline error', async () => {
    const onSubmit = vi.fn();
    render(
      <EvalConfigForm
        initial={{ vendor_name: '示例厂商', sample_size: 9999 }}
        onSubmit={onSubmit}
      />,
    );

    // 真实浏览器里的「触发评估」按钮 click 会提交表单；jsdom 下需直接 submit form
    const form = screen.getByTestId('eval-config-form');
    fireEvent.submit(form);

    await waitFor(() => {
      expect(
        screen.getByText(`样本数需在 ${SAMPLE_SIZE_MIN}–${SAMPLE_SIZE_MAX} 之间`),
      ).toBeInTheDocument();
    });
    expect(onSubmit).not.toHaveBeenCalled();

    // 改成合法值就能提交
    fireEvent.change(screen.getByTestId('sample_size'), { target: { value: '80' } });
    fireEvent.submit(form);

    await waitFor(() => {
      expect(onSubmit).toHaveBeenCalledTimes(1);
    });
  });

  it('rejects empty endpoint when use_mock_ai is off', async () => {
    render(
      <EvalConfigForm
        initial={{
          vendor_name: '示例厂商',
          use_mock_ai: false,
          vendor_endpoint: '   ',
          vendor_api_key: 'sk-valid',
        }}
      />,
    );

    const form = screen.getByTestId('eval-config-form');
    fireEvent.submit(form);

    await waitFor(() => {
      expect(screen.getByText('使用真实 API 时，端点不能为空')).toBeInTheDocument();
    });
  });

  it('rejects empty API Key when use_mock_ai is off', async () => {
    render(
      <EvalConfigForm
        initial={{
          vendor_name: '示例厂商',
          use_mock_ai: false,
          vendor_endpoint: 'https://api.vendor.com/v1',
          vendor_api_key: '',
        }}
      />,
    );

    const form = screen.getByTestId('eval-config-form');
    fireEvent.submit(form);

    await waitFor(() => {
      expect(screen.getByText('使用真实 API 时，请填写 API Key')).toBeInTheDocument();
    });
  });

  it('validates sensitive_distribution bounds and total > 0', async () => {
    const onSubmit = vi.fn();
    // 子用例 1：分布总和 = 0 → 拒绝
    const { unmount } = render(
      <EvalConfigForm
        initial={{
          vendor_name: '示例厂商',
          sensitive_distribution: { age_group: 0, sex: 0, comorbidity_cluster: 0 },
        }}
        onSubmit={onSubmit}
      />,
    );

    let form = screen.getByTestId('eval-config-form');
    fireEvent.submit(form);

    await waitFor(() => {
      expect(screen.getByText('敏感属性分布总和必须 > 0')).toBeInTheDocument();
    });
    expect(onSubmit).not.toHaveBeenCalled();

    // 把单个 weight 改成 0.6 / 0.0 / 0.4（合 = 1.0）→ 通过
    fireEvent.change(screen.getByTestId('dist-age_group'), { target: { value: '0.6' } });
    fireEvent.change(screen.getByTestId('dist-comorbidity_cluster'), { target: { value: '0.4' } });
    form = screen.getByTestId('eval-config-form');
    fireEvent.submit(form);

    await waitFor(() => {
      expect(onSubmit).toHaveBeenCalledTimes(1);
    });

    unmount();

    // 子用例 2：weight 越界 → 个体错误
    render(
      <EvalConfigForm
        initial={{
          vendor_name: '示例厂商',
          sensitive_distribution: { age_group: 1.5, sex: 0.3, comorbidity_cluster: 0.3 },
        }}
      />,
    );
    form = screen.getByTestId('eval-config-form');
    fireEvent.submit(form);
    await waitFor(() => {
      expect(screen.getByText('age_group 权重需 ∈ [0, 1]')).toBeInTheDocument();
    });
  });

  it('submits a complete VendorConfig when validation passes', async () => {
    const onSubmit = vi.fn();
    render(
      <EvalConfigForm
        initial={{
          vendor_name: '示例医疗 AI',
          vendor_endpoint: 'https://api.vendor.com/v1',
          vendor_api_key: 'sk-abc',
          use_mock_ai: false,
          modality: 'imaging',
          sample_size: 250,
          sensitive_distribution: {
            age_group: 0.5,
            sex: 0.2,
            comorbidity_cluster: 0.3,
          },
          test_operator: '信息科-王工',
        }}
        onSubmit={onSubmit}
      />,
    );

    const form = screen.getByTestId('eval-config-form');
    fireEvent.submit(form);

    await waitFor(() => {
      expect(onSubmit).toHaveBeenCalledTimes(1);
    });

    const cfg = onSubmit.mock.calls[0][0] as VendorConfig;
    expect(cfg.vendor_name).toBe('示例医疗 AI');
    expect(cfg.use_mock_ai).toBe(false);
    expect(cfg.modality).toBe('imaging');
    expect(cfg.sample_size).toBe(250);
    expect(cfg.sensitive_distribution.age_group).toBe(0.5);
    expect(cfg.test_operator).toBe('信息科-王工');
  });

  it('reset button restores initial values and invokes onReset', () => {
    const onReset = vi.fn();
    render(
      <EvalConfigForm
        initial={{
          vendor_name: '初始厂商',
          sample_size: 200,
          test_operator: '初始操作员',
        }}
        onReset={onReset}
      />,
    );

    // 改三个字段
    fireEvent.change(screen.getByTestId('vendor_name'), {
      target: { value: '临时厂商' },
    });
    fireEvent.change(screen.getByTestId('sample_size'), { target: { value: '50' } });
    fireEvent.change(screen.getByTestId('test_operator'), {
      target: { value: '临时操作员' },
    });

    fireEvent.click(screen.getByTestId('reset-eval'));

    expect(onReset).toHaveBeenCalledTimes(1);
    expect((screen.getByTestId('vendor_name') as HTMLInputElement).value).toBe('初始厂商');
    expect((screen.getByTestId('sample_size') as HTMLInputElement).value).toBe('200');
    expect((screen.getByTestId('test_operator') as HTMLInputElement).value).toBe('初始操作员');
  });

  it('uses DEFAULT_VENDOR_CONFIG defaults when no initial is provided', () => {
    render(<EvalConfigForm />);
    // 来自 store.ts 默认值
    expect((screen.getByTestId('use_mock_ai') as HTMLInputElement).checked).toBe(
      DEFAULT_VENDOR_CONFIG.use_mock_ai,
    );
    expect((screen.getByTestId('modality') as HTMLSelectElement).value).toBe(
      DEFAULT_VENDOR_CONFIG.modality,
    );
    expect((screen.getByTestId('sample_size') as HTMLInputElement).value).toBe(
      String(DEFAULT_VENDOR_CONFIG.sample_size),
    );
  });
});
