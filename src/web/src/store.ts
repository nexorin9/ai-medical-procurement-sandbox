// 全局 zustand store：保存当前评分结果、权重、厂商配置等。
// 不直接调 API；API 由 BFF 层承担（/api/evaluate, /api/report/:id, /api/compare）。
// 这样组件可纯读 store 渲染，URL/BFF 解耦。
import { create } from 'zustand';

/** 风险等级枚举（与后端 src/core/scoring/risk_grade.py 一致） */
export type RiskGrade = 'low' | 'medium' | 'high' | 'unacceptable' | 'insufficient_data';

/** 三类基准分项（0–100） */
export interface SubScores {
  adversarial: number | null;
  bias: number | null;
  probe: number | null;
}

/** 加权总分（0–100） */
export interface ScoringOutput {
  report_id: string;
  model_id: string;
  model_name?: string;
  vendor?: string;
  modality?: 'imaging' | 'text' | 'timeseries' | 'mixed';
  score: number;
  grade: RiskGrade;
  sub_scores: SubScores;
  attribution?: Record<string, number>;
  baseline_diff?: Record<string, { self: number; vendor: number; delta: number }>;
  model_comparison?: Array<{ model_id: string; model_name?: string; score: number; grade: RiskGrade }>;
  created_at: string; // ISO 8601
  test_operator?: string;
}

/** 权重配置（adversarial / bias / probe 三个维度） */
export interface WeightConfig {
  adversarial: number;
  bias: number;
  probe: number;
}

/** 厂商评估配置（评估运行表单 + 留痕） */
export interface VendorConfig {
  vendor_name: string;
  vendor_endpoint: string;
  vendor_api_key: string; // 仅前端占位；真正调用走 BFF
  use_mock_ai: boolean;
  modality: 'imaging' | 'text' | 'timeseries' | 'mixed';
  sample_size: number;
  sensitive_distribution: Record<string, number>;
  test_operator: string;
}

/** 默认权重（与 config/scoring_weights.yaml 对齐：0.4 / 0.3 / 0.3） */
export const DEFAULT_WEIGHTS: WeightConfig = {
  adversarial: 0.4,
  bias: 0.3,
  probe: 0.3,
};

/** 默认厂商配置 */
export const DEFAULT_VENDOR_CONFIG: VendorConfig = {
  vendor_name: '',
  vendor_endpoint: '',
  vendor_api_key: '',
  use_mock_ai: true,
  modality: 'text',
  sample_size: 100,
  sensitive_distribution: { age_group: 0.3, sex: 0.3, comorbidity_cluster: 0.4 },
  test_operator: '',
};

interface AppState {
  // 当前评分结果（可能为空）
  currentScoring: ScoringOutput | null;
  // 权重（可由 WeightSliders 实时调整）
  weights: WeightConfig;
  // 厂商配置（可由 EvalConfigForm 编辑）
  vendorConfig: VendorConfig;
  // 历史评分（用于横向对比 / 版本对比）
  history: ScoringOutput[];

  // mutators
  setCurrentScoring: (s: ScoringOutput | null) => void;
  setWeights: (w: WeightConfig) => void;
  setVendorConfig: (cfg: Partial<VendorConfig>) => void;
  pushHistory: (s: ScoringOutput) => void;
  clearHistory: () => void;
}

/** 校验权重和 = 1.0，容差 1e-6；归一化失败抛错 */
export function validateWeights(w: WeightConfig): void {
  const sum = w.adversarial + w.bias + w.probe;
  if (Math.abs(sum - 1.0) > 1e-6) {
    throw new Error(`权重和必须为 1.0，当前为 ${sum.toFixed(6)}`);
  }
}

/** 归一化权重（拖动滑块时调用），保证和 = 1.0 */
export function normalizeWeights(w: WeightConfig): WeightConfig {
  const sum = w.adversarial + w.bias + w.probe;
  if (sum <= 0) {
    return { ...DEFAULT_WEIGHTS };
  }
  return {
    adversarial: w.adversarial / sum,
    bias: w.bias / sum,
    probe: w.probe / sum,
  };
}

export const useAppStore = create<AppState>((set) => ({
  currentScoring: null,
  weights: { ...DEFAULT_WEIGHTS },
  vendorConfig: { ...DEFAULT_VENDOR_CONFIG },
  history: [],

  setCurrentScoring: (s) => set({ currentScoring: s }),
  setWeights: (w) => set({ weights: w }),
  setVendorConfig: (cfg) =>
    set((state) => ({ vendorConfig: { ...state.vendorConfig, ...cfg } })),
  pushHistory: (s) =>
    set((state) => ({ history: [...state.history, s].slice(-20) })),
  clearHistory: () => set({ history: [] }),
}));

/** 等级 → 中文标签 + 颜色（供 RiskGradeCard 等组件复用） */
export const GRADE_LABEL: Record<RiskGrade, string> = {
  low: '低风险',
  medium: '中风险',
  high: '高风险',
  unacceptable: '不可接受',
  insufficient_data: '数据不足',
};

export const GRADE_COLOR: Record<RiskGrade, string> = {
  low: 'var(--grade-low)',
  medium: 'var(--grade-medium)',
  high: 'var(--grade-high)',
  unacceptable: 'var(--grade-unacceptable)',
  insufficient_data: 'var(--fg-muted)',
};
