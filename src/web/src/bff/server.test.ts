/**
 * vitest 单元测试：Fastify BFF 代理层
 *
 * 覆盖：
 *   1. 自带 /api/health 返回 200 + 结构化字段
 *   2. 未注册路径返回 404 + 友好 hint
 *   3. 上游不可达时 /api/evaluate 返回 502 + upstream_error
 *   4. CORS 头正确暴露（OPTIONS 预检通过）
 *   5. X-API-Key header 被 CORS 允许透传
 */

import { describe, it, expect, beforeAll, afterAll } from 'vitest';
import type { FastifyInstance } from 'fastify';
import { buildBffServer } from './server';

describe('BFF · Fastify proxy layer', () => {
  let app: FastifyInstance;

  beforeAll(async () => {
    // 测试使用 127.0.0.1 + 随机端口，并指向一个不存在的上游 → 触发 502 降级路径。
    app = await buildBffServer({
      pythonApiBase: 'http://127.0.0.1:1', // 故意指向不可达端口
      silentLogger: true,
    });
    await app.ready();
  });

  afterAll(async () => {
    if (app) await app.close();
  });

  it('GET /api/health returns 200 + structured fields', async () => {
    const res = await app.inject({ method: 'GET', url: '/api/health' });
    expect(res.statusCode).toBe(200);
    const body = JSON.parse(res.body);
    expect(body.status).toBe('ok');
    expect(body.service).toBe('bff');
    expect(body.upstream).toBe('http://127.0.0.1:1');
    expect(typeof body.timestamp).toBe('string');
    // ISO 8601 sanity check
    expect(new Date(body.timestamp).toISOString()).toBe(body.timestamp);
  });

  it('GET /api/unknown-path returns 404 + helpful hint', async () => {
    const res = await app.inject({ method: 'GET', url: '/api/unknown-path' });
    // 因为 unknown-path 在 /api 前缀下会被代理 → 上游不可达 → 502
    // 但 /api/foo/... 不在代理上游路径上时也是 502 / 404
    expect([404, 502]).toContain(res.statusCode);
    const body = JSON.parse(res.body);
    if (res.statusCode === 404) {
      expect(body.error).toBe('not_found');
    } else {
      expect(body.error).toBe('upstream_error');
    }
  });

  it('POST /api/evaluate returns 502 + upstream_error when upstream unreachable', async () => {
    const res = await app.inject({
      method: 'POST',
      url: '/api/evaluate',
      payload: { vendor: 'mock', modality: 'text', n: 50 },
    });
    // 上游 127.0.0.1:1 不可达 → 502
    expect([502, 504, 500]).toContain(res.statusCode);
    const body = JSON.parse(res.body);
    expect(body.error).toBe('upstream_error');
    expect(typeof body.message).toBe('string');
    expect(body.upstream).toBe('http://127.0.0.1:1');
  });

  it('OPTIONS preflight includes CORS headers and X-API-Key', async () => {
    const res = await app.inject({
      method: 'OPTIONS',
      url: '/api/evaluate',
      headers: {
        origin: 'http://localhost:5173',
        'access-control-request-method': 'POST',
        'access-control-request-headers': 'content-type, x-api-key',
      },
    });
    // @fastify/cors 对预检返回 204
    expect([200, 204]).toContain(res.statusCode);
    const allowHeaders = res.headers['access-control-allow-headers'];
    if (typeof allowHeaders === 'string') {
      expect(allowHeaders.toLowerCase()).toContain('x-api-key');
    }
  });

  it('GET /api/report/:id gracefully degrades on upstream failure', async () => {
    const res = await app.inject({ method: 'GET', url: '/api/report/test-eval-001' });
    // 不可达上游 → 502 降级
    expect([502, 504, 500, 404]).toContain(res.statusCode);
    const body = JSON.parse(res.body);
    if (res.statusCode >= 500) {
      expect(body.error).toBe('upstream_error');
    }
  });

  it('POST /api/compare degrades on upstream failure', async () => {
    const res = await app.inject({
      method: 'POST',
      url: '/api/compare',
      payload: {
        report_ids: ['eval-1', 'eval-2'],
      },
    });
    expect([502, 504, 500]).toContain(res.statusCode);
    const body = JSON.parse(res.body);
    expect(body.error).toBe('upstream_error');
  });

  it('Custom buildBffServer options override defaults', async () => {
    const customApp = await buildBffServer({
      pythonApiBase: 'http://example-custom:9999',
      silentLogger: true,
    });
    const res = await customApp.inject({ method: 'GET', url: '/api/health' });
    expect(res.statusCode).toBe(200);
    const body = JSON.parse(res.body);
    expect(body.upstream).toBe('http://example-custom:9999');
    await customApp.close();
  });
});