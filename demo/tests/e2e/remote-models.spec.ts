// For a build with a remote VITE_MODEL_BASE_URL: the models must come from there and nowhere else.
// Run with the same VITE_MODEL_BASE_URL as the build.
import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { expect, test, type Request } from '@playwright/test';
import { DATASETS, MODELS } from '../../src/config';
import { open } from './helpers';

const base = (process.env.VITE_MODEL_BASE_URL ?? '').replace(/\/$/, '');

for (const dataset of DATASETS) {
  test(`${dataset} models are downloaded from VITE_MODEL_BASE_URL`, async ({ page, context }) => {
    test.skip(!base.startsWith('https://'), 'VITE_MODEL_BASE_URL is not a remote URL');
    const requests: Request[] = [];
    context.on('request', (r) => { if (r.url().split('?')[0]!.endsWith('.onnx') || r.redirectedFrom()) requests.push(r); });
    await open(page, dataset);

    for (const task of ['detector', 'classifier'] as const) {
      const url = `${base}/${dataset}/${MODELS[dataset][task].file}`;
      let request = requests.find((r) => r.url() === url);
      expect(request, `no request for ${url}`).toBeDefined();
      while (request!.redirectedTo()) request = request!.redirectedTo()!; // Hugging Face redirects to its CDN
      const response = await request!.response();
      expect(response?.status()).toBe(200);
      console.log(`${response!.status()} ${url} (served by ${new URL(request!.url()).host})`);
    }
    expect(requests.filter((r) => new URL(r.url()).pathname.startsWith('/models/'))).toEqual([]);
    // The app only reports Ready after size and SHA-256 matched, and this context started with an empty cache.
    await expect(page.locator('#progress')).not.toContainText('from cache');
  });
}

test('the page is served cross-origin isolated with the headers in public/_headers', async ({ page }) => {
  const file = readFileSync(resolve(import.meta.dirname, '../../public/_headers'), 'utf8');
  const response = await page.goto('/');
  for (const name of ['Cross-Origin-Opener-Policy', 'Cross-Origin-Embedder-Policy']) {
    expect(response!.headers()[name.toLowerCase()]).toBe(file.match(new RegExp(`${name}: (\\S+)`))![1]);
  }
  expect(await page.evaluate(() => crossOriginIsolated)).toBe(true);
});
