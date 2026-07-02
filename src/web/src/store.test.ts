// store 单元测试：覆盖权重校验、归一化、默认值与 mutator。
import { describe, expect, it } from 'vitest';
import {
  DEFAULT_VENDOR_CONFIG,
  DEFAULT_WEIGHTS,
  GRADE_COLOR,
  GRADE_LABEL,
  normalizeWeights,
  useAppStore,
  validateWeights,
} from './store';

describe('store defaults', () => {
  it('exposes default weights that sum to 1.0', () => {
    expect(DEFAULT_WEIGHTS.adversarial + DEFAULT_WEIGHTS.bias + DEFAULT_WEIGHTS.probe).toBeCloseTo(1.0);
    expect(() => validateWeights(DEFAULT_WEIGHTS)).not.toThrow();
  });

  it('exposes default vendor config with mock enabled', () => {
    expect(DEFAULT_VENDOR_CONFIG.use_mock_ai).toBe(true);
    expect(DEFAULT_VENDOR_CONFIG.sample_size).toBe(100);
  });

  it('provides labels and colors for all risk grades', () => {
    for (const g of ['low', 'medium', 'high', 'unacceptable', 'insufficient_data'] as const) {
      expect(GRADE_LABEL[g]).toBeTruthy();
      expect(GRADE_COLOR[g]).toBeTruthy();
    }
  });
});

describe('normalizeWeights', () => {
  it('renormalizes weights so they sum to 1.0', () => {
    const out = normalizeWeights({ adversarial: 0.5, bias: 0.3, probe: 0.3 });
    expect(out.adversarial + out.bias + out.probe).toBeCloseTo(1.0);
  });

  it('returns defaults when sum is zero or negative', () => {
    const out = normalizeWeights({ adversarial: 0, bias: 0, probe: 0 });
    expect(out).toEqual(DEFAULT_WEIGHTS);
  });
});

describe('validateWeights', () => {
  it('throws when sum is not 1.0', () => {
    expect(() => validateWeights({ adversarial: 0.5, bias: 0.3, probe: 0.1 })).toThrow();
  });
});

describe('useAppStore mutators', () => {
  it('updates weights and vendor config', () => {
    const { setWeights, setVendorConfig, weights, vendorConfig } = useAppStore.getState();
    setWeights({ adversarial: 0.2, bias: 0.5, probe: 0.3 });
    setVendorConfig({ vendor_name: 'test-vendor', sample_size: 50 });
    const after = useAppStore.getState();
    expect(after.weights).toEqual({ adversarial: 0.2, bias: 0.5, probe: 0.3 });
    expect(after.vendorConfig.vendor_name).toBe('test-vendor');
    expect(after.vendorConfig.sample_size).toBe(50);
    // 恢复默认，避免污染后续测试
    useAppStore.getState().setWeights(weights);
    useAppStore.getState().setVendorConfig(vendorConfig);
  });
});
