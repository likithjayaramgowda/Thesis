import { expect, test } from '@playwright/test';

test('the header links to the pipeline page, whose stages work by keyboard and hover', async ({ page }) => {
  const errors: string[] = [];
  page.on('pageerror', (e) => errors.push(e.message));
  await page.goto('/');
  await page.getByRole('link', { name: 'Pipeline' }).click();
  await expect(page).toHaveURL(/how/);
  const panel = page.locator('#panel');
  await expect(page.getByRole('button', { name: 'Datasets' })).toHaveAttribute('aria-pressed', 'true');

  await page.getByRole('button', { name: 'Train', exact: true }).focus();
  await expect(panel.locator('h2')).toHaveText('Train');
  await page.keyboard.press('Tab');
  await expect(panel.locator('h2')).toHaveText('Export');
  await expect(panel.getByRole('link', { name: 'results/corrected/bench_v2_yolo_map.csv' })).toBeVisible();

  await page.getByRole('button', { name: 'NMS', exact: true }).hover();
  await expect(panel.locator('h2')).toHaveText('NMS');
  expect(errors).toEqual([]);
});

test.describe('on a phone', () => {
  test.use({ viewport: { width: 390, height: 844 }, hasTouch: true });

  test('shows the stages as a list and opens the explanation under the tapped one', async ({ page }) => {
    await page.goto('/how.html');
    await expect(page.locator('.sdi-how-diagram')).toBeHidden();
    await page.getByRole('button', { name: 'Verdict' }).tap();
    await expect(page.locator('li:has(button[data-stage="verdict"]) #panel h2')).toHaveText('Verdict');
    expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBeLessThanOrEqual(390);
  });
});
