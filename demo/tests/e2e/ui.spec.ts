import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { expect, test } from '@playwright/test';
import { open } from './helpers';

const sample = (path: string) => resolve(import.meta.dirname, '../../public/samples', path);

test('shows a result, re-filters without running the model, and caches the models', async ({ page }) => {
  const errors: string[] = [];
  page.on('pageerror', (e) => errors.push(e.message));
  await open(page, 'NEU-DET', 'wasm');
  await expect(page.locator('#status')).toContainText('WebAssembly');
  await page.getByTitle('patches_128.jpg').click();
  await expect(page.locator('#latency tr')).toHaveCount(5);
  await expect(page.locator('#gate')).toHaveText(/REJECT|open/);

  const latency = await page.locator('#latency').innerText();
  await page.locator('#conf').fill('0.9');
  await expect(page.locator('#reason')).toContainText('at or above 0.90');
  await page.locator('#truth').check();
  await expect(page.locator('#reason')).toContainText('Ground truth');
  expect(await page.locator('#latency').innerText()).toBe(latency);

  await page.locator('#conf').fill('0.05');
  await page.locator('#crops').check();
  await expect(page.locator('#latency')).toContainText('Classifier (image + crops)');

  // Second visit: both models come from the Cache API.
  await open(page, 'NEU-DET', 'wasm');
  await expect(page.locator('#progress')).toContainText(/from cache[\s\S]*from cache/);
  expect(errors).toEqual([]);
});

test('accepts uploads by file input and drag-and-drop without sending them anywhere', async ({ page }) => {
  const sent: string[] = [];
  page.on('request', (r) => { if (r.method() !== 'GET') sent.push(`${r.method()} ${r.url()}`); });
  await open(page, 'KSDD2', 'wasm');
  await expect(page.locator('#crops-field')).toBeHidden();
  await page.locator('#file').setInputFiles(sample('KSDD2/ksdd2_Test_20080.jpg'));
  await expect(page.locator('#verdict')).toHaveText(/PASS|FAIL/);
  await page.locator('#truth').check();
  await expect(page.locator('#reason')).toContainText('No ground truth for uploads');

  await open(page, 'KSDD2', 'wasm');
  const base64 = readFileSync(sample('KSDD2/ksdd2_Test_20969.jpg')).toString('base64');
  const data = await page.evaluateHandle((b64) => {
    const transfer = new DataTransfer();
    const bytes = Uint8Array.from(atob(b64), (c) => c.charCodeAt(0));
    transfer.items.add(new File([bytes], 'x.jpg', { type: 'image/jpeg' }));
    return transfer;
  }, base64);
  await page.dispatchEvent('#drop', 'drop', { dataTransfer: data });
  await expect(page.locator('#verdict')).toHaveText(/PASS|FAIL/);
  expect(sent).toEqual([]);
});

test('runs one pass over the samples, stops by itself and summarises it', async ({ page }) => {
  await open(page, 'DAGM', 'wasm');
  const n = await page.locator('.sdi-part').count();
  expect(n).toBeGreaterThan(1);
  await page.locator('#rate').fill('15');
  await page.getByRole('button', { name: 'Run line' }).click();
  await expect(page.locator('#summary')).toBeVisible({ timeout: 120_000 });
  // It ended on its own after exactly one pass: nothing is running and the button offers a new run.
  await expect(page.getByRole('button', { name: 'Run line' })).toBeVisible();
  await expect(page.locator('#s-inspected')).toHaveText(String(n));
  await expect(page.locator('#sum-inspected')).toHaveText(String(n));
  await page.waitForTimeout(1500);
  await expect(page.locator('#s-inspected')).toHaveText(String(n)); // no second lap
  for (const id of ['#s-fps', '#s-p50', '#s-p95', '#sum-fps', '#sum-p50', '#sum-p95']) await expect(page.locator(id)).toHaveText(/^\d+\.\d$/);
  const fps = Number(await page.locator('#s-fps').textContent());
  expect(fps).toBeLessThanOrEqual(16);
  if (fps < 15 * 0.95) await expect(page.locator('#keep-up')).toContainText('does not keep up');

  // Run again resets the counters and the summary, then ends after another N.
  await page.getByRole('button', { name: 'Run again' }).click();
  await expect(page.locator('#summary')).toBeHidden();
  await expect(page.locator('#summary')).toBeVisible({ timeout: 120_000 });
  await expect(page.locator('#sum-inspected')).toHaveText(String(n));

  // Switching dataset resets the line.
  await page.getByRole('button', { name: 'KSDD2', exact: true }).click();
  await expect(page.locator('#s-inspected')).toHaveText('0');
  await expect(page.locator('#summary')).toBeHidden();
});

test('Stop ends the run early and keeps the partial counts without a summary', async ({ page }) => {
  await open(page, 'DAGM', 'wasm');
  const n = await page.locator('.sdi-part').count();
  await page.locator('#rate').fill('2');
  await page.getByRole('button', { name: 'Run line' }).click();
  await expect.poll(async () => Number(await page.locator('#s-inspected').textContent()), { timeout: 60_000 }).toBeGreaterThanOrEqual(2);
  await page.getByRole('button', { name: 'Stop' }).click();
  const kept = Number(await page.locator('#s-inspected').textContent());
  expect(kept).toBeLessThan(n);
  await page.waitForTimeout(1200);
  expect(Number(await page.locator('#s-inspected').textContent())).toBe(kept);
  await expect(page.locator('#summary')).toBeHidden();
});

test('uses WebAssembly by default, and falls back to it when the WebGPU box is ticked without a hardware GPU', async ({ page }) => {
  await page.goto('/');
  await page.getByRole('button', { name: 'DAGM', exact: true }).click();
  await expect(page.locator('#status')).toHaveText(/^Ready. Running on WebAssembly/, { timeout: 120_000 });
  await expect(page.locator('#gpu')).not.toBeChecked();
  const hardware = await page.evaluate(async () => {
    const adapter = await navigator.gpu?.requestAdapter();
    return Boolean(adapter && !adapter.info.isFallbackAdapter);
  });
  test.skip(hardware, 'this browser has a hardware GPU; the fallback is not reached');
  await page.locator('#gpu').check();
  await expect(page.locator('#status')).toHaveText(/WebAssembly.*WebGPU not used/, { timeout: 120_000 });
  await expect(page.locator('#gpu-note')).toBeHidden();
});
