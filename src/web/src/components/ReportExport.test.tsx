// ReportExport 测试：覆盖 9 个核心场景
//   1) 默认三按钮（PDF / DOCX / JSON）渲染
//   2) 无 report_id 时按钮全部 disabled，且提示「请先运行评估」
//   3) 单格式下载成功：触发 fetch + 文件名正确 + 状态切到 done
//   4) 单格式下载失败（HTTP 500）→ 状态切到 error，按钮仍可重试
//   5) 超时（AbortError）→ 状态 error + 提示「请求超时」
//   6) onExported 回调被触发（含 filename）
//   7) onError 回调被触发（含 Error 对象）
//   8) JSON 失败不影响 PDF / DOCX：每按钮状态独立
//   9) 文件名清洗：model_id / report_id 含非法字符时替换为下划线
import { afterEach, describe, expect, it, vi } from 'vitest';
import { fireEvent, render, screen, waitFor } from '@testing-library/react';
import {
  ReportExport,
  EXPORT_FORMATS,
  FORMAT_LABEL,
  makeFilename,
  type ExportFormat,
} from './ReportExport';
import type { ScoringOutput } from '../store';

const scoring: ScoringOutput = {
  report_id: 'rpt-2026-001',
  model_id: 'openai/gpt-4o-medical',
  modality: 'text',
  score: 71.0,
  grade: 'medium',
  sub_scores: { adversarial: 80, bias: 70, probe: 60 },
  created_at: '2026-07-02T10:30:00Z',
};

afterEach(() => {
  vi.restoreAllMocks();
});

describe('ReportExport', () => {
  it('renders three export buttons and the format labels', () => {
    render(<ReportExport scoring={scoring} />);

    expect(screen.getByTestId('report-export')).toBeInTheDocument();
    expect(EXPORT_FORMATS).toHaveLength(3);
    for (const fmt of EXPORT_FORMATS) {
      expect(screen.getByTestId(`export-btn-${fmt}`)).toBeInTheDocument();
      expect(screen.getByTestId(`export-msg-${fmt}`)).toBeInTheDocument();
    }
    expect(screen.getByText(`导出 ${FORMAT_LABEL.pdf}`)).toBeInTheDocument();
    expect(screen.getByText(`导出 ${FORMAT_LABEL.docx}`)).toBeInTheDocument();
    expect(screen.getByText(`导出 ${FORMAT_LABEL.json}`)).toBeInTheDocument();
  });

  it('disables all buttons and shows hint when scoring has no report_id', () => {
    render(<ReportExport scoring={null} />);

    for (const fmt of EXPORT_FORMATS) {
      const btn = screen.getByTestId(`export-btn-${fmt}`) as HTMLButtonElement;
      expect(btn.disabled).toBe(true);
    }
    expect(screen.getByTestId('report-export-status').textContent).toBe('请先运行评估');
  });

  it('triggers fetch and shows done state on successful PDF download', async () => {
    const fakeBlob = new Blob(['%PDF-fake'], { type: 'application/pdf' });
    const fetchImpl = vi.fn().mockResolvedValue({
      ok: true,
      status: 200,
      blob: async () => fakeBlob,
    });

    // 拦截 createObjectURL + <a>.click() 以避免 jsdom 报错（不验证副作用）
    const origCreate = URL.createObjectURL;
    URL.createObjectURL = vi.fn(() => 'blob:fake');
    URL.revokeObjectURL = vi.fn();
    const clickSpy = vi
      .spyOn(HTMLAnchorElement.prototype, 'click')
      .mockImplementation(() => {});

    render(<ReportExport scoring={scoring} fetchImpl={fetchImpl as unknown as typeof fetch} />);

    fireEvent.click(screen.getByTestId('export-btn-pdf'));

    expect(fetchImpl).toHaveBeenCalledTimes(1);
    const [url, init] = fetchImpl.mock.calls[0];
    expect(url).toBe('/api/report/rpt-2026-001/export?format=pdf');
    expect(init.method).toBe('GET');

    await waitFor(() => {
      expect(screen.getByTestId('export-msg-pdf').textContent).toContain('已下载 PDF');
    });

    expect(clickSpy).toHaveBeenCalledTimes(1);
    URL.createObjectURL = origCreate;
  });

  it('surfaces HTTP 500 as error state and lets user retry', async () => {
    const fetchImpl = vi
      .fn()
      .mockResolvedValue({ ok: false, status: 500, statusText: 'Internal Server Error' });

    render(<ReportExport scoring={scoring} fetchImpl={fetchImpl as unknown as typeof fetch} />);

    fireEvent.click(screen.getByTestId('export-btn-docx'));

    await waitFor(() => {
      expect(screen.getByTestId('export-msg-docx').textContent).toContain('HTTP 500');
    });

    // 仍然可点击 → 重试
    const btn = screen.getByTestId('export-btn-docx') as HTMLButtonElement;
    expect(btn.disabled).toBe(false);
    expect(fetchImpl).toHaveBeenCalledTimes(1);

    fireEvent.click(screen.getByTestId('export-btn-docx'));
    expect(fetchImpl).toHaveBeenCalledTimes(2);
  });

  it('handles timeout (AbortError) gracefully with friendly message', async () => {
    const fetchImpl = vi.fn().mockImplementation((_url, init?: RequestInit) => {
      // 立即 abort → 抛出 AbortError
      return new Promise((_, reject) => {
        init?.signal?.addEventListener('abort', () => {
          const err = new Error('aborted');
          err.name = 'AbortError';
          reject(err);
        });
      });
    });

    render(
      <ReportExport scoring={scoring} fetchImpl={fetchImpl as unknown as typeof fetch} timeoutMs={1} />,
    );

    fireEvent.click(screen.getByTestId('export-btn-json'));

    await waitFor(
      () => {
        expect(screen.getByTestId('export-msg-json').textContent).toContain('请求超时');
      },
      { timeout: 2000 },
    );
  });

  it('invokes onExported callback with format and filename on success', async () => {
    const onExported = vi.fn();
    const fakeBlob = new Blob(['{}'], { type: 'application/json' });
    const fetchImpl = vi.fn().mockResolvedValue({
      ok: true,
      status: 200,
      blob: async () => fakeBlob,
    });
    URL.createObjectURL = vi.fn(() => 'blob:fake');
    URL.revokeObjectURL = vi.fn();
    vi.spyOn(HTMLAnchorElement.prototype, 'click').mockImplementation(() => {});

    render(
      <ReportExport
        scoring={scoring}
        fetchImpl={fetchImpl as unknown as typeof fetch}
        onExported={onExported}
      />,
    );

    fireEvent.click(screen.getByTestId('export-btn-json'));

    await waitFor(() => {
      expect(onExported).toHaveBeenCalledTimes(1);
    });
    const [fmt, fname] = onExported.mock.calls[0] as [ExportFormat, string];
    expect(fmt).toBe('json');
    expect(fname).toMatch(/openai_gpt-4o-medical_rpt-2026-001_.*\.json/);
  });

  it('invokes onError callback with Error instance on failure', async () => {
    const onError = vi.fn();
    const fetchImpl = vi
      .fn()
      .mockResolvedValue({ ok: false, status: 404, statusText: 'Not Found' });

    render(
      <ReportExport
        scoring={scoring}
        fetchImpl={fetchImpl as unknown as typeof fetch}
        onError={onError}
      />,
    );

    fireEvent.click(screen.getByTestId('export-btn-pdf'));

    await waitFor(() => {
      expect(onError).toHaveBeenCalledTimes(1);
    });
    const [fmt, err] = onError.mock.calls[0] as [ExportFormat, Error];
    expect(fmt).toBe('pdf');
    expect(err).toBeInstanceOf(Error);
    expect(err.message).toContain('HTTP 404');
  });

  it('keeps per-button state independent: JSON failure does not affect PDF/DOCX', async () => {
    const fetchImpl = vi.fn().mockImplementation((url: string) => {
      if (url.includes('format=json')) {
        return Promise.resolve({ ok: false, status: 503, statusText: 'Service Unavailable' });
      }
      const fakeBlob = new Blob(['ok'], { type: 'application/octet-stream' });
      return Promise.resolve({ ok: true, status: 200, blob: async () => fakeBlob });
    });
    URL.createObjectURL = vi.fn(() => 'blob:fake');
    URL.revokeObjectURL = vi.fn();
    vi.spyOn(HTMLAnchorElement.prototype, 'click').mockImplementation(() => {});

    render(<ReportExport scoring={scoring} fetchImpl={fetchImpl as unknown as typeof fetch} />);

    fireEvent.click(screen.getByTestId('export-btn-json'));
    fireEvent.click(screen.getByTestId('export-btn-pdf'));

    await waitFor(() => {
      expect(screen.getByTestId('export-msg-json').textContent).toContain('HTTP 503');
    });
    await waitFor(() => {
      expect(screen.getByTestId('export-msg-pdf').textContent).toContain('已下载 PDF');
    });

    // DOCX 完全未触发
    expect(screen.getByTestId('export-msg-docx').textContent?.trim()).toBe('');
  });

  it('strips illegal filename characters from model_id and report_id', () => {
    const odd: ScoringOutput = {
      ...scoring,
      model_id: 'vendor/xxx:foo*bar?',
      report_id: 'rpt\\2026|id',
    };
    const fname = makeFilename(odd, 'pdf');
    // \ / : * ? " < > | 都要被替换为 _
    expect(fname).not.toMatch(/[\\/:*?"<>|]/);
    expect(fname.startsWith('vendor_xxx_foo_bar__rpt_2026_id_')).toBe(true);
    expect(fname.endsWith('.pdf')).toBe(true);
  });
});
