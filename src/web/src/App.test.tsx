// 骨架冒烟测试：验证 App 渲染、Layout 导航可见、/dashboard 渲染 currentScoring 状态。
import { describe, expect, it } from 'vitest';
import { render, screen } from '@testing-library/react';
import { MemoryRouter } from 'react-router-dom';
import App from './App';

describe('App skeleton', () => {
  it('renders the layout sidebar with all four nav items', () => {
    render(
      <MemoryRouter initialEntries={['/dashboard']}>
        <App />
      </MemoryRouter>,
    );
    expect(screen.getByText('AI 医疗采购沙盘')).toBeInTheDocument();
    // 导航条与页面标题都可能匹配，使用 getAllByText 确认两者均渲染
    expect(screen.getAllByText(/总览 Dashboard/).length).toBeGreaterThanOrEqual(1);
    expect(screen.getAllByText(/运行评估 Run/).length).toBeGreaterThanOrEqual(1);
    expect(screen.getAllByText(/报告 Report/).length).toBeGreaterThanOrEqual(1);
    expect(screen.getAllByText(/配置 Config/).length).toBeGreaterThanOrEqual(1);
  });

  it('redirects "/" to /dashboard', () => {
    render(
      <MemoryRouter initialEntries={['/']}>
        <App />
      </MemoryRouter>,
    );
    // /dashboard 页面会显示 "当前评分" 标题
    expect(screen.getByText('当前评分（store）')).toBeInTheDocument();
  });

  it('shows the empty state when no scoring has been triggered', () => {
    render(
      <MemoryRouter initialEntries={['/dashboard']}>
        <App />
      </MemoryRouter>,
    );
    expect(screen.getByText('尚未触发评估')).toBeInTheDocument();
  });

  it('renders the 404 page for unknown routes', () => {
    render(
      <MemoryRouter initialEntries={['/nope']}>
        <App />
      </MemoryRouter>,
    );
    expect(screen.getByText('404')).toBeInTheDocument();
  });
});
