import { expect, type Page } from '@playwright/test';
import type { Dataset } from '../../src/config';

export async function open(page: Page, dataset: Dataset, provider?: 'wasm' | 'webgpu') {
  await page.goto(provider ? `/?ep=${provider}` : '/');
  await page.getByRole('button', { name: dataset, exact: true }).click();
  await expect(page.locator('#status')).toHaveText(/^(Ready|Error)/, { timeout: 120_000 });
  await expect(page.locator('#status')).toHaveText(/^Ready/);
}
