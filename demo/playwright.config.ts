import { defineConfig } from '@playwright/test';

export default defineConfig({
  testDir: 'tests/e2e',
  timeout: 300_000,
  workers: 1,
  reporter: 'list',
  use: {
    baseURL: 'http://localhost:4173',
    // The guide drawer opens on a first visit and covers the page. These tests start with it closed;
    // tests/e2e/guide.spec.ts starts from an empty storage to cover the first visit.
    storageState: { cookies: [], origins: [{ origin: 'http://localhost:4173', localStorage: [{ name: 'sdi-demo:guide-open', value: '0' }] }] },
    // PW_GPU=1 asks headless Chromium for the real GPU. Without a hardware adapter the WebGPU tests skip.
    launchOptions: {
      args: process.env.PW_GPU
        ? ['--enable-unsafe-webgpu', '--enable-features=Vulkan', '--use-angle=vulkan', '--ignore-gpu-blocklist', '--enable-gpu']
        : [],
    },
    channel: process.env.PW_CHANNEL,
  },
  webServer: { command: 'npm run preview -- --port 4173 --strictPort', url: 'http://localhost:4173', reuseExistingServer: false },
});
