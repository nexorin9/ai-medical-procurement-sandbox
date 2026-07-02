/**
 * Fastify BFF（Backend for Frontend）代理层
 *
 * 作用：
 *   - 把浏览器对 /api/* 的请求代理到 Python FastAPI 后端（端口 8000）。
 *   - 解决跨域（CORS）和后端直接暴露给前端的安全/结构问题。
 *   - 提供健康检查端点。
 *   - 把上游不可达 / 5xx 转换为结构化 502 JSON。
 *
 * 路由：
 *   - POST /api/evaluate    → 启动一次评估
 *   - GET  /api/report/:id  → 拉取某次评估的完整报告
 *   - POST /api/compare     → 横向对比多个模型 / 版本
 *   - GET  /api/health      → 健康检查（不依赖上游）
 *
 * 启动方式：
 *   - npm run bff:dev   （tsx watch 模式，端口默认 9001）
 *   - npm run bff:start （tsx 单次启动）
 */

import Fastify, { FastifyInstance, FastifyRequest, FastifyReply } from 'fastify';
import cors from '@fastify/cors';

const PYTHON_API_BASE = process.env.PYTHON_API_BASE || 'http://localhost:8000';
const BFF_PORT = Number(process.env.BFF_PORT || 9001);
const BFF_HOST = process.env.BFF_HOST || '0.0.0.0';

export interface BffServerOptions {
  /** 测试或本地覆盖后端地址 */
  pythonApiBase?: string;
  /** 测试或本地覆盖 BFF 监听端口 */
  port?: number;
  /** 测试或本地覆盖 BFF 监听地址 */
  host?: string;
  /** 静默日志（用于测试） */
  silentLogger?: boolean;
}

/**
 * 在 Node 22+ 内置 fetch，跨版本用 undici 作为底层 http client 的 fallback。
 * 优先使用全局 fetch，无副作用、零依赖。
 */
async function fetchUpstream(
  url: string,
  init: { method: string; headers: Record<string, string>; body?: string },
): Promise<{ status: number; bodyText: string; bodyJson: unknown }> {
  const res = await fetch(url, init);
  const text = await res.text();
  let bodyJson: unknown = text;
  try {
    bodyJson = JSON.parse(text);
  } catch {
    // 非 JSON 体（HTML 错误页等），保留为字符串
    bodyJson = text;
  }
  return { status: res.status, bodyText: text, bodyJson };
}

/**
 * 处理 /api/evaluate 转发：POST → Python /api/evaluate
 */
async function handleEvaluate(
  req: FastifyRequest,
  reply: FastifyReply,
  upstream: string,
): Promise<void> {
  try {
    const headers: Record<string, string> = {
      'Content-Type': 'application/json',
    };
    // 透传 X-API-Key 给上游，便于后端鉴权。
    const apiKey = req.headers['x-api-key'];
    if (typeof apiKey === 'string') headers['X-API-Key'] = apiKey;

    const result = await fetchUpstream(`${upstream}/api/evaluate`, {
      method: 'POST',
      headers,
      body: typeof req.body === 'string' ? req.body : JSON.stringify(req.body ?? {}),
    });
    reply.code(result.status).send(result.bodyJson);
  } catch (err) {
    reply.code(502).send({
      error: 'upstream_error',
      message: (err as Error).message || 'BFF upstream failure',
      route: '/api/evaluate',
      upstream,
      timestamp: new Date().toISOString(),
    });
  }
}

/**
 * 处理 /api/report/:id 转发：GET → Python /api/report/:id
 */
async function handleGetReport(
  req: FastifyRequest<{ Params: { id: string } }>,
  reply: FastifyReply,
  upstream: string,
): Promise<void> {
  try {
    const result = await fetchUpstream(`${upstream}/api/report/${encodeURIComponent(req.params.id)}`, {
      method: 'GET',
      headers: {},
    });
    reply.code(result.status).send(result.bodyJson);
  } catch (err) {
    reply.code(502).send({
      error: 'upstream_error',
      message: (err as Error).message || 'BFF upstream failure',
      route: `/api/report/${req.params.id}`,
      upstream,
      timestamp: new Date().toISOString(),
    });
  }
}

/**
 * 处理 /api/compare 转发：POST → Python /api/compare
 */
async function handleCompare(
  req: FastifyRequest,
  reply: FastifyReply,
  upstream: string,
): Promise<void> {
  try {
    const headers: Record<string, string> = {
      'Content-Type': 'application/json',
    };
    const apiKey = req.headers['x-api-key'];
    if (typeof apiKey === 'string') headers['X-API-Key'] = apiKey;

    const result = await fetchUpstream(`${upstream}/api/compare`, {
      method: 'POST',
      headers,
      body: typeof req.body === 'string' ? req.body : JSON.stringify(req.body ?? {}),
    });
    reply.code(result.status).send(result.bodyJson);
  } catch (err) {
    reply.code(502).send({
      error: 'upstream_error',
      message: (err as Error).message || 'BFF upstream failure',
      route: '/api/compare',
      upstream,
      timestamp: new Date().toISOString(),
    });
  }
}

/**
 * 构造 Fastify BFF 实例（不自动 listen），便于 vitest 注入。
 */
export async function buildBffServer(opts: BffServerOptions = {}): Promise<FastifyInstance> {
  const upstream = opts.pythonApiBase || PYTHON_API_BASE;
  const silent = opts.silentLogger ?? false;

  const app = Fastify({
    logger: silent
      ? false
      : {
          level: process.env.LOG_LEVEL || 'info',
        },
    trustProxy: true,
    bodyLimit: 10 * 1024 * 1024, // 10 MB；评估结果可能较大
  });

  // CORS：浏览器直连 BFF 时需要；BFF → FastAPI 在同源网络上无需 CORS。
  await app.register(cors, {
    origin: true,
    credentials: true,
    methods: ['GET', 'POST', 'PUT', 'DELETE', 'OPTIONS', 'PATCH'],
    allowedHeaders: ['Content-Type', 'Authorization', 'X-API-Key'],
    exposedHeaders: ['X-Request-Id', 'X-Audit-Hash'],
  });

  // 自带健康检查（不依赖上游）：用于容器 / docker-compose 的 healthcheck。
  app.get('/api/health', async (_req, reply) => {
    return reply.code(200).send({
      status: 'ok',
      service: 'bff',
      upstream,
      timestamp: new Date().toISOString(),
    });
  });

  // 业务路由：手动转发到上游，并捕获网络错误返回结构化 502。
  app.post('/api/evaluate', async (req, reply) => handleEvaluate(req, reply, upstream));
  app.get<{ Params: { id: string } }>('/api/report/:id', async (req, reply) =>
    handleGetReport(req, reply, upstream),
  );
  app.post('/api/compare', async (req, reply) => handleCompare(req, reply, upstream));

  // 全局错误兜底：路由内部未捕获的异常 → 502。
  app.setErrorHandler((err: unknown, _req, reply) => {
    const e = err as { statusCode?: number; message?: string };
    const code = e.statusCode ?? 502;
    const status = code >= 400 && code < 600 ? code : 502;
    reply.code(status).send({
      error: 'upstream_error',
      message: e.message || 'BFF upstream failure',
      upstream,
      timestamp: new Date().toISOString(),
    });
  });

  app.setNotFoundHandler((_req, reply) => {
    reply.code(404).send({
      error: 'not_found',
      message: 'Route not found in BFF',
      hint: 'Use /api/evaluate, /api/report/:id, /api/compare, /api/health',
    });
  });

  return app;
}

/**
 * 直接启动 BFF（生产模式 CLI）。
 * 仅在以 `tsx src/bff/server.ts` 直接执行时触发。
 */
async function main(): Promise<void> {
  const app = await buildBffServer({});
  try {
    await app.listen({ port: BFF_PORT, host: BFF_HOST });
    // eslint-disable-next-line no-console
    console.log(`BFF listening on http://${BFF_HOST}:${BFF_PORT} → ${PYTHON_API_BASE}`);
  } catch (err) {
    // eslint-disable-next-line no-console
    console.error('Fatal BFF startup error:', err);
    process.exit(1);
  }
}

// 入口探测：只在作为主模块执行时启动；被 import 时不启动。
const isMainModule =
  typeof process !== 'undefined' &&
  process.argv[1] &&
  /bff\/server\.ts$|bff\/server\.js$/.test(process.argv[1]);

if (isMainModule) {
  main().catch((err) => {
    // eslint-disable-next-line no-console
    console.error('Fatal BFF startup error:', err);
    process.exit(1);
  });
}