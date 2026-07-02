// Layout：左侧导航 + 顶部条 + 右侧内容区。CSS 全部内联（避免额外 CSS-in-JS 依赖）。
import { NavLink, Outlet } from 'react-router-dom';

const navItems = [
  { to: '/dashboard', label: '总览 Dashboard', hint: '查看历史评分与最新一次结果' },
  { to: '/run', label: '运行评估 Run', hint: '配置厂商信息并触发三类基准' },
  { to: '/report', label: '报告 Report', hint: '查看 NMPA 字段映射与下载 PDF/docx' },
  { to: '/config', label: '配置 Config', hint: '权重 / 阈值 / 敏感属性 / mock 开关' },
];

export function Layout() {
  return (
    <div style={{ display: 'flex', height: '100vh', overflow: 'hidden' }}>
      <aside
        style={{
          width: 220,
          background: '#1d2b3a',
          color: '#e3e8ef',
          padding: '20px 0',
          flexShrink: 0,
          display: 'flex',
          flexDirection: 'column',
        }}
      >
        <div style={{ padding: '0 20px 18px 20px', borderBottom: '1px solid #2d3e52' }}>
          <div style={{ fontSize: 16, fontWeight: 600 }}>AI 医疗采购沙盘</div>
          <div style={{ fontSize: 12, color: '#8895a4', marginTop: 4 }}>Pre-procurement Sandbox</div>
        </div>
        <nav style={{ padding: '12px 0', flex: 1 }}>
          {navItems.map((item) => (
            <NavLink
              key={item.to}
              to={item.to}
              style={({ isActive }) => ({
                display: 'block',
                padding: '10px 20px',
                color: isActive ? '#ffffff' : '#b8c2cf',
                background: isActive ? '#2466c4' : 'transparent',
                textDecoration: 'none',
                fontSize: 14,
                borderLeft: isActive ? '3px solid #8fb5ec' : '3px solid transparent',
              })}
            >
              {item.label}
              <div style={{ fontSize: 11, color: '#8895a4', marginTop: 2 }}>{item.hint}</div>
            </NavLink>
          ))}
        </nav>
        <div style={{ padding: '12px 20px', fontSize: 11, color: '#5a6b7d', borderTop: '1px solid #2d3e52' }}>
          v0.1.0 · MIT
        </div>
      </aside>
      <main style={{ flex: 1, display: 'flex', flexDirection: 'column', overflow: 'hidden' }}>
        <header
          style={{
            height: 48,
            background: '#ffffff',
            borderBottom: '1px solid var(--border)',
            display: 'flex',
            alignItems: 'center',
            padding: '0 24px',
            fontSize: 14,
            color: 'var(--fg-secondary)',
            flexShrink: 0,
          }}
        >
          <span>医疗 AI 采购前自测沙盘</span>
          <span style={{ marginLeft: 'auto', fontSize: 12, color: 'var(--fg-muted)' }}>
            评估 → 评分 → NMPA 字段映射
          </span>
        </header>
        <div style={{ flex: 1, padding: 24, overflow: 'auto', background: 'var(--bg-page)' }}>
          <Outlet />
        </div>
      </main>
    </div>
  );
}
