import { existsSync, readFileSync, writeFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { afterAll, describe, expect, it } from 'vitest';
import { CLS_SIZE, DET_SIZE, classifierInput, detectorInput, letterboxGeometry, resizeLinear, roundHalfEven, type Rgba } from '../../src/lib/preprocess';

const DIR = resolve(import.meta.dirname, '../../.tensors');
interface Entry { name: string; width: number; height: number; scale: number; left: number; top: number }

const bytes = (file: string) => readFileSync(resolve(DIR, file));
const floats = (file: string) => new Float32Array(new Uint8Array(bytes(file)).buffer);

function rgba(file: string, width: number, height: number): Rgba {
  const rgb = bytes(file);
  const data = new Uint8Array(width * height * 4).fill(255);
  for (let p = 0; p < width * height; p++) data.set(rgb.subarray(p * 3, p * 3 + 3), p * 4);
  return { data, width, height };
}

function maxAbsDiff(a: Float32Array, b: Float32Array) {
  expect(a.length).toBe(b.length);
  let max = 0;
  for (let i = 0; i < a.length; i++) max = Math.max(max, Math.abs(a[i]! - b[i]!));
  return max;
}

describe('letterbox basics', () => {
  it('rounds halves to even like Python', () => {
    expect([0.5, 1.5, 2.5, -0.5, 1.4, 1.6].map(roundHalfEven)).toEqual([0, 2, 2, 0, 1, 2]);
  });

  it('centres a wide image', () => {
    expect(letterboxGeometry(1280, 720)).toEqual({ scale: 0.5, newW: 640, newH: 360, left: 0, top: 140 });
  });

  it('pads with 114 and keeps the image unscaled when it already fits', () => {
    const image = { data: new Uint8Array(640 * 320 * 4).fill(255), width: 640, height: 320 };
    const { tensor, top } = detectorInput(image);
    expect(top).toBe(160);
    expect(tensor[0]).toBe(Math.fround(114 / 255));
    expect(tensor[160 * DET_SIZE]).toBe(1);
  });

  it('keeps a constant image constant when resizing', () => {
    const out = resizeLinear(new Uint8Array(7 * 5 * 3).fill(200), 7, 5, 31, 13);
    expect(new Set(out)).toEqual(new Set([200]));
  });
});

// The dumps are large and git-ignored. A missing dump fails instead of skipping.
describe('against tensors dumped from tools/make_demo_fixtures.py', () => {
  if (!existsSync(resolve(DIR, 'meta.json'))) {
    it('needs the dumps', () => { throw new Error('run: python tools/dump_demo_tensors.py (from the repository root)'); });
    return;
  }
  const meta = JSON.parse(bytes('meta.json').toString()) as { samples: Entry[]; synthetic: Entry[]; opencv: string };
  const rows: string[] = [];
  const record = (step: string, set: string, n: number, worst: number) => {
    process.stdout.write(`${step}, ${n} ${set}: max abs difference ${worst}\n`);
    rows.push(`${step},${set},${n},${worst},${meta.opencv}`);
  };
  afterAll(() => {
    if (!process.env.WRITE_PARITY_CSV) return;
    writeFileSync(resolve(DIR, '../../results/corrected/demo_preprocessing_parity.csv'),
      `step,images,n_images,max_abs_difference,opencv\n${rows.join('\n')}\n`);
  });

  for (const [set, entries, count] of [['samples', meta.samples, 48], ['synthetic shapes', meta.synthetic, 8]] as const) {
    it(`detector letterbox, ${set}`, () => {
      expect(entries).toHaveLength(count);
      let worst = 0;
      for (const e of entries) {
        const ours = detectorInput(rgba(`${e.name}.cv2.rgb`, e.width, e.height));
        expect([ours.scale, ours.left, ours.top]).toEqual([e.scale, e.left, e.top]);
        worst = Math.max(worst, maxAbsDiff(ours.tensor, floats(`${e.name}.det.f32`)));
      }
      record('letterbox', set, count, worst);
      expect(worst).toBe(0);
    }, 120_000);

    it(`classifier input, ${set}`, () => {
      let worst = 0;
      for (const e of entries) {
        const ours = classifierInput(rgba(`${e.name}.pil.rgb`, e.width, e.height));
        expect(ours).toHaveLength(3 * CLS_SIZE * CLS_SIZE);
        worst = Math.max(worst, maxAbsDiff(ours, floats(`${e.name}.cls.f32`)));
      }
      record('classifier_input', set, count, worst);
      expect(worst).toBe(0);
    }, 120_000);
  }
});
