// App.tsx：路由表 + Layout + 错误边界。
// 路由：
//   /            → 重定向到 /dashboard
//   /dashboard   → 总览（历史评分 + 最新一次结果）— 后续任务 36–39 会替换为真实组件
//   /run         → 运行评估（厂商配置 + 触发按钮）— 后续任务 39 / 40
//   /report      → 报告（NMPA 字段映射 + 导出 PDF/docx/JSON）— 后续任务 39
//   /config      → 配置（权重 / 阈值 / 敏感属性 / mock 开关）— 后续任务 37
import { Navigate, Route, Routes } from 'react-router-dom';
import { Layout } from './components/Layout';
import { ErrorBoundary } from './components/ErrorBoundary';
import { PlaceholderPage } from './components/PlaceholderPage';
import { useAppStore } from './store';

function DashboardPage() {
  const current = useAppStore((s) => s.currentScoring);
  const history = useAppStore((s) => s.history);
  return (
    <PlaceholderPage
      title="总览 Dashboard"
      description="展示最近一次评估的等级卡片、三类分项与历史评分轨迹。"
      bullets={[
        'RiskGradeCard：顶部风险等级彩色块 + 总分大字（任务 36）',
        'ScoringDashboard：三类分项柱状图 + 权重百分比（任务 36）',
        '历史评分轨迹：展示最近 20 次 run 的分数与等级变化',
      ]}
    >
      <div
        style={{
          marginTop: 16,
          padding: 16,
          background: 'var(--bg-card)',
          border: '1px solid var(--border)',
          borderRadius: 'var(--radius-card)',
        }}
      >
        <div style={{ fontSize: 13, color: 'var(--fg-muted)' }}>当前评分（store）</div>
        <div style={{ fontSize: 14, marginTop: 4 }}>
          {current
            ? `${current.model_id} · ${current.score.toFixed(1)} · ${current.grade}`
            : '尚未触发评估'}
        </div>
        <div style={{ fontSize: 13, color: 'var(--fg-muted)', marginTop: 12 }}>历史评分（最近 20 次）</div>
        <div style={{ fontSize: 14, marginTop: 4 }}>{history.length} 条</div>
      </div>
    </PlaceholderPage>
  );
}

function RunPage() {
  return (
    <PlaceholderPage
      title="运行评估 Run"
      description="配置厂商信息、模态、样本量与敏感属性分布，触发三类基准并返回评分。"
      bullets={[
        'EvalConfigForm：厂商端点 / API Key / 模态 / 样本数 / 敏感属性分布（任务 39）',
        'WeightSliders：三类权重实时调整（任务 37）',
        '运行后写入 currentScoring + pushHistory',
      ]}
    />
  );
}

function ReportPage() {
  return (
    <PlaceholderPage
      title="报告 Report"
      description="查看 NMPA 字段映射结果，导出 PDF / docx / JSON 与审计 trail。"
      bullets={[
        'AttributionView：SHAP / Integrated Gradients 归因可视化（任务 38）',
        'ReportExport：PDF / docx / JSON 三格式一键下载（任务 39）',
        '签字位 + 时间戳 + 审计 trail 与后端 render_full_nmpa_report 对齐',
      ]}
    />
  );
}

function ConfigPage() {
  return (
    <PlaceholderPage
      title="配置 Config"
      description="调整权重、阈值、敏感属性、mock 开关与日志级别；与 config/*.yaml 双向同步。"
      bullets={[
        'WeightSliders：adversarial / bias / probe 权重实时调整 + 归一化校验（任务 37）',
        '敏感属性映射：与 config/sensitive_attrs.yaml 同步',
        'NMPA 字段映射预览：与 config/nmpa_fields.yaml 同步',
      ]}
    />
  );
}

export default function App() {
  return (
    <ErrorBoundary>
      <Routes>
        <Route element={<Layout />}>
          <Route index element={<Navigate to="/dashboard" replace />} />
          <Route path="/dashboard" element={<DashboardPage />} />
          <Route path="/run" element={<RunPage />} />
          <Route path="/report" element={<ReportPage />} />
          <Route path="/config" element={<ConfigPage />} />
          <Route
            path="*"
            element={
              <div style={{ padding: 24 }}>
                <h2>404</h2>
                <p>页面不存在。</p>
              </div>
            }
          />
        </Route>
      </Routes>
    </ErrorBoundary>
  );
}
