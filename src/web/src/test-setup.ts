// vitest 启动配置：注册 @testing-library/jest-dom 匹配器 + 清理副作用。
import '@testing-library/jest-dom/vitest';
import { afterEach } from 'vitest';
import { cleanup } from '@testing-library/react';

afterEach(() => {
  cleanup();
});
