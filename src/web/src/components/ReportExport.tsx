// ReportExport：当前评分结果的三格式一键下载（PDF / docx / JSON）。
// 通过 BFF（/api/report/:id/export?format=pdf|docx|json）取文件，浏览器下载到本地。
// - 空评分场景（无 currentScoring.report_id）→ 三个按钮全部置灰 + 提示
// - 单格式失败（HTTP 4xx/5xx）→ 该按钮独立报错，不影响其它格式
// - 失败后可点击同一按钮重试；成功后给出 1.5s 内「已下载 X」状态提示
import { useState } from 'react';
import type { ScoringOutput } from '../store';

/** 三种导出格式 */
export type ExportFormat = 'pdf' | 'docx' | 'json';

export const EXPORT_FORMATS: readonly ExportFormat[] = ['pdf', 'docx', 'json'] as const;

export const FORMAT_LABEL: Record<ExportFormat, string> = {
  pdf: 'PDF',
  docx: 'DOCX',
  json: 'JSON',
};

/** 文件名后缀与 MIME */
export const FORMAT_MIME: Record<ExportFormat, string> = {
  pdf: 'application/pdf',
  docx: 'application/vnd.openxmlformats-officedocument.wordprocessingml.document',
  json: 'application/json',
};

export const FORMAT_EXT: Record<ExportFormat, string> = {
  pdf: 'pdf',
  docx: 'docx',
  json: 'json',
};

export interface ReportExportProps {
  scoring: ScoringOutput | null;
  /** BFF 基础路径前缀（默认 `/api`，Vite proxy 已配 /api → FastAPI :8000） */
  bffBase?: string;
  /** 单次 fetch 超时（毫秒），默认 15000 */
  timeoutMs?: number;
  /** 注入式 fetch（便于测试/沙盘） */
  fetchImpl?: typeof fetch;
  /** 成功/失败的回调，便于外部加载态/审计日志 */
  onExported?: (format: ExportFormat, filename: string) => void;
  onError?: (format: ExportFormat, err: Error) => void;
}

/** 单按钮状态 */
type ButtonStatus = 'idle' | 'downloading' | 'done' | 'error';

interface ButtonState {
  status: ButtonStatus;
  message?: string;
}

/** 默认报告 id（无评分时兜底占位，避免空指针） */
const PLACEHOLDER_REPORT_ID = 'placeholder';

/** 输出文件名规则：<model_id>_<report_id>_<yyyymmddHHMMSS>.<ext>（导出便于测试） */
export function makeFilename(scoring: ScoringOutput | null, format: ExportFormat): string {
  const ts = new Date().toISOString().replace(/[-:T]/g, '').slice(0, 14); // YYYYMMDDHHMMSS
  const modelId = scoring?.model_id ?? 'unknown-model';
  const reportId = scoring?.report_id ?? PLACEHOLDER_REPORT_ID;
  // 清洗非法字符（Windows 文件名规则）
  const safeModel = modelId.replace(/[\\/:*?"<>|]/g, '_');
  const safeReport = reportId.replace(/[\\/:*?"<>|]/g, '_');
  return `${safeModel}_${safeReport}_${ts}.${FORMAT_EXT[format]}`;
}

/** 浏览器侧触发下载（Blob → <a download>）。 */
function triggerDownload(blob: Blob, filename: string): void {
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = filename;
  a.style.display = 'none';
  document.body.appendChild(a);
  a.click();
  document.body.removeChild(a);
  // 给浏览器一瞬间去触发保存对话框，再回收 ObjectURL
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

export function ReportExport({
  scoring,
  bffBase = '/api',
  timeoutMs = 15000,
  fetchImpl,
  onExported,
  onError,
}: ReportExportProps) {
  const [states, setStates] = useState<Record<ExportFormat, ButtonState>>({
    pdf: { status: 'idle' },
    docx: { status: 'idle' },
    json: { status: 'idle' },
  });

  const reportId = scoring?.report_id ?? null;
  const disabled = !reportId;

  const updateState = (format: ExportFormat, patch: Partial<ButtonState>) => {
    setStates((prev) => ({ ...prev, [format]: { ...prev[format], ...patch } }));
  };

  const handleExport = async (format: ExportFormat) => {
    if (!reportId) return;
    const fname = makeFilename(scoring, format);
    updateState(format, { status: 'downloading', message: '准备下载…' });
    const f: typeof fetch = fetchImpl ?? fetch;
    const ctrl = new AbortController();
    const timer = setTimeout(() => ctrl.abort(), timeoutMs);
    const url = `${bffBase}/report/${encodeURIComponent(reportId)}/export?format=${format}`;
    try {
      const resp = await f(url, {
        method: 'GET',
        credentials: 'same-origin',
        signal: ctrl.signal,
      });
      if (!resp.ok) {
        throw new Error(`HTTP ${resp.status} ${resp.statusText}`);
      }
      const blob = await resp.blob();
      triggerDownload(blob, fname);
      updateState(format, { status: 'done', message: `已下载 ${FORMAT_LABEL[format]}` });
      onExported?.(format, fname);
      setTimeout(() => updateState(format, { status: 'idle', message: undefined }), 1500);
    } catch (err: unknown) {
      const e = err instanceof Error ? err : new Error(String(err));
      const msg =
        e.name === 'AbortError'
          ? '请求超时，请稍后重试'
          : e.message || '下载失败';
      updateState(format, { status: 'error', message: msg });
      onError?.(format, e);
    } finally {
      clearTimeout(timer);
    }
  };

  const cardStyle = {
    background: 'var(--bg-card)',
    border: '1px solid var(--border)',
    borderRadius: 'var(--radius-card)',
    boxShadow: 'var(--shadow-card)',
    padding: '20px 24px',
    marginTop: 16,
  } as const;

  const btnBase: React.CSSProperties = {
    padding: '8px 14px',
    border: '1px solid var(--border-strong)',
    borderRadius: 'var(--radius-input)',
    background: 'var(--bg-card)',
    color: 'var(--fg-primary)',
    fontWeight: 500,
  };

  return (
    <div data-testid="report-export" style={cardStyle}>
      <div style={{ display: 'flex', alignItems: 'baseline', justifyContent: 'space-between' }}>
        <div>
          <div style={{ fontSize: 15, fontWeight: 600 }}>导出报告</div>
          <div style={{ fontSize: 12, color: 'var(--fg-muted)', marginTop: 2 }}>
            NMPA《人工智能医疗器械注册审查指导原则》字段映射 → PDF / DOCX / JSON
          </div>
        </div>
        <div style={{ fontSize: 12, color: 'var(--fg-muted)' }} data-testid="report-export-status">
          {disabled ? '请先运行评估' : `Report ID: ${reportId}`}
        </div>
      </div>

      <div
        style={{
          display: 'grid',
          gridTemplateColumns: 'repeat(3, 1fr)',
          gap: 12,
          marginTop: 16,
        }}
      >
        {EXPORT_FORMATS.map((fmt) => {
          const st = states[fmt];
          return (
            <div key={fmt} data-testid={`export-cell-${fmt}`} style={{ display: 'flex', flexDirection: 'column' }}>
              <button
                type="button"
                data-testid={`export-btn-${fmt}`}
                disabled={disabled || st.status === 'downloading'}
                aria-label={`导出 ${FORMAT_LABEL[fmt]} 报告`}
                onClick={() => handleExport(fmt)}
                style={{
                  ...btnBase,
                  background:
                    st.status === 'error'
                      ? 'var(--bg-elevated)'
                      : 'var(--accent-soft)',
                  borderColor:
                    st.status === 'error' ? 'var(--grade-unacceptable)' : 'var(--accent)',
                  color:
                    st.status === 'error' ? 'var(--grade-unacceptable)' : 'var(--accent)',
                  fontWeight: 600,
                }}
              >
                {st.status === 'downloading'
                  ? '下载中…'
                  : `导出 ${FORMAT_LABEL[fmt]}`}
              </button>
              <div
                data-testid={`export-msg-${fmt}`}
                style={{
                  fontSize: 11,
                  marginTop: 6,
                  minHeight: 16,
                  color:
                    st.status === 'error'
                      ? 'var(--grade-unacceptable)'
                      : st.status === 'done'
                        ? 'var(--grade-low)'
                        : 'var(--fg-muted)',
                }}
              >
                {st.message ?? ' '}
              </div>
            </div>
          );
        })}
      </div>
    </div>
  );
}

export default ReportExport;
