import { expect, test } from '@playwright/test';

// A first visit: nothing stored yet.
test.use({ storageState: { cookies: [], origins: [] } });

test('guide drawer opens on a first visit, traps focus, closes with Esc and is remembered', async ({ page }) => {
  await page.goto('/');
  const dialog = page.getByRole('dialog', { name: 'How it works' });
  await expect(dialog).toBeVisible();
  await expect(page.getByRole('button', { name: 'Close guide' })).toBeFocused();

  // The step text takes the width of the column, not one word per line.
  const step = page.locator('.sdi-steps li > span').first();
  expect((await step.boundingBox())!.width).toBeGreaterThan(200);

  // Focus stays inside while it is open.
  for (let i = 0; i < 12; i++) {
    await page.keyboard.press('Tab');
    expect(await page.evaluate(() => !!document.activeElement?.closest('.sdi-drawer'))).toBe(true);
  }
  await page.getByRole('tab', { name: 'What it does' }).click();
  await expect(page.locator('.sdi-why')).toContainText('approximate location');

  await page.keyboard.press('Escape');
  await expect(dialog).toBeHidden();
  await expect(page.locator('#guide-toggle')).toBeFocused();

  await page.reload(); // remembered as closed
  await expect(page.getByRole('dialog')).toBeHidden();
  await page.locator('#guide-toggle').click();
  await expect(page.getByRole('dialog')).toBeVisible();
  await page.reload(); // remembered as open
  await expect(page.getByRole('dialog')).toBeVisible();
});

test('NEU-DET leads with the defect type and never says PASS or FAIL', async ({ page }) => {
  await page.goto('/?ep=wasm');
  await page.keyboard.press('Escape');
  await page.getByRole('button', { name: 'NEU-DET', exact: true }).click();
  await expect(page.locator('#status')).toHaveText(/^Ready/, { timeout: 120_000 });
  await page.getByTitle('patches_128.jpg').click();
  await expect(page.locator('#verdict')).toHaveText(/^Defect type: \S+ \(\d\.\d\d\)$/);
  await expect(page.locator('#panel')).not.toContainText(/PASS|FAIL/);
  await expect(page.locator('#stamp')).toBeEmpty();
});
