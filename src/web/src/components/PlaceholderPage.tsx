// 简易占位页：供 Task #35（骨架）使用；后续任务会替换为真实组件。
import { ReactNode } from 'react';

interface PlaceholderPageProps {
  title: string;
  description: string;
  bullets?: string[];
  children?: ReactNode;
}

export function PlaceholderPage({ title, description, bullets, children }: PlaceholderPageProps) {
  return (
    <div>
      <h1 style={{ fontSize: 22, margin: '0 0 8px 0', color: 'var(--fg-primary)' }}>{title}</h1>
      <p style={{ color: 'var(--fg-secondary)', margin: '0 0 20px 0' }}>{description}</p>
      {bullets && (
        <div
          style={{
            background: 'var(--bg-card)',
            border: '1px solid var(--border)',
            borderRadius: 'var(--radius-card)',
            padding: 18,
            boxShadow: 'var(--shadow-card)',
          }}
        >
          <div style={{ fontSize: 13, color: 'var(--fg-muted)', marginBottom: 8 }}>本页将提供：</div>
          <ul style={{ margin: 0, paddingLeft: 18, color: 'var(--fg-secondary)' }}>
            {bullets.map((b, idx) => (
              <li key={idx} style={{ marginBottom: 4 }}>{b}</li>
            ))}
          </ul>
        </div>
      )}
      {children}
    </div>
  );
}
