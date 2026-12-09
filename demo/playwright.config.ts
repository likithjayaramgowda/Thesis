import { defineConfig } from '@playwright/test';

export default defineConfig({
  testDir: 'tests/e2e',
  timeout: 300_000,
  workers: 1,
  reporter: 'list',
  use: {
    baseURL: 'http://localhost:4173',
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
