// Every fixture image, run in the browser, compared with Python onnxruntime (public/fixtures/<ds>.json).
import { appendFileSync, existsSync, readFileSync, writeFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { expect, test } from '@playwright/test';
import { DATASETS } from '../../src/config';
import { DEFAULT_CONF, iou, type Box } from '../../src/lib/detect';
import type { Result } from '../../src/protocol';
import { open } from './helpers';

const MIN_IOU = 0.95;
const MAX_PROB_DIFF = 0.02;
// Rows are appended: delete the file before regenerating it.
const CSV = resolve(import.meta.dirname, `../../../results/corrected/demo_browser_parity${process.env.PW_GPU ? '_webgpu' : ''}.csv`);
const HEADER = 'dataset,provider,browser,n_images,n_expected_boxes,n_matched_boxes,min_iou,max_confidence_diff,max_class_probability_diff,n_failures\n';

interface Fixture {
  images: {
    file: string;
    detections: { class: string; confidence: number; x1: number; y1: number; x2: number; y2: number }[];
    classification: { class: string; probabilities: Record<string, number> };
  }[];
}

function writeRow(row: string) {
  if (!process.env.WRITE_PARITY_CSV) return;
  if (!existsSync(CSV)) writeFileSync(CSV, HEADER);
  appendFileSync(CSV, `${row}\n`);
}

// 'default' is what a visitor gets: WebAssembly unless they tick the WebGPU box.
for (const provider of ['wasm', 'webgpu', 'default'] as const) {
  for (const dataset of DATASETS) {
    test(`${dataset} matches the fixtures on ${provider}`, async ({ page, browser }) => {
      await page.goto('/');
      if (provider === 'webgpu') {
        const hardware = await page.evaluate(async () => {
          const adapter = await navigator.gpu?.requestAdapter();
          return Boolean(adapter && !adapter.info.isFallbackAdapter);
        });
        test.skip(!hardware, 'no hardware WebGPU adapter in this browser (set PW_GPU=1)');
      }
      await open(page, dataset, provider === 'default' ? undefined : provider);
      const used = await page.locator('#status').getAttribute('data-provider');
      const label = provider === 'default' ? `default:${used}` : provider;
      const fixture: Fixture = JSON.parse(readFileSync(resolve(import.meta.dirname, `../../public/fixtures/${dataset}.json`), 'utf8'));
      expect(fixture.images).toHaveLength(16);

      const failures: string[] = [];
      let expected = 0, matched = 0, minIou = 1, confDiff = 0, probDiff = 0;
      for (const want of fixture.images) {
        const got: Result = await page.evaluate((file) => (window as any).demo.inspectSample(file), want.file);
        const say = (text: string) => failures.push(`${want.file}: ${text}`);

        if (got.classification.className !== want.classification.class) {
          say(`classifier top-1 ${got.classification.className}, expected ${want.classification.class}`);
        }
        for (const [name, p] of Object.entries(want.classification.probabilities)) {
          const diff = Math.abs(got.classification.probabilities[name]! - p);
          probDiff = Math.max(probDiff, diff);
          if (!(diff <= MAX_PROB_DIFF)) say(`probability of ${name} differs by ${diff.toFixed(4)}`);
        }

        const left = got.detections.filter((d) => d.confidence >= DEFAULT_CONF);
        expected += want.detections.length;
        for (const w of want.detections) {
          const box: Box = [w.x1, w.y1, w.x2, w.y2];
          let best = -1;
          for (let i = 0; i < left.length; i++) if (best < 0 || iou(box, left[i]!.box) > iou(box, left[best]!.box)) best = i;
          const overlap = best < 0 ? 0 : iou(box, left[best]!.box);
          if (overlap < MIN_IOU) { say(`${w.class} box (conf ${w.confidence}) has no partner, best IoU ${overlap.toFixed(3)}`); continue; }
          const d = left.splice(best, 1)[0]!;
          matched++;
          minIou = Math.min(minIou, overlap);
          const diff = Math.abs(d.confidence - w.confidence);
          confDiff = Math.max(confDiff, diff);
          if (d.className !== w.class) say(`box class ${d.className}, expected ${w.class}`);
          if (diff > MAX_PROB_DIFF) say(`box confidence differs by ${diff.toFixed(4)}`);
        }
        for (const d of left) say(`extra ${d.className} box, conf ${d.confidence.toFixed(4)}`);
      }

      const row = [dataset, label, `${browser.browserType().name()} ${browser.version()}`, fixture.images.length, expected, matched,
        matched ? minIou.toFixed(6) : '', matched ? confDiff.toFixed(6) : '', probDiff.toFixed(6), failures.length].join(',');
      console.log(row);
      writeRow(row);
      expect(failures).toEqual([]);
    });
  }
}
