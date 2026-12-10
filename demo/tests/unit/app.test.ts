import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { describe, expect, it } from 'vitest';
import { DATASETS, MODELS, modelUrl } from '../../src/config';
import { resizeBilinearAA } from '../../src/lib/preprocess';
import { lineCounts, percentile, verdict } from '../../src/lib/verdict';

const root = resolve(import.meta.dirname, '../..');
const read = (path: string) => readFileSync(resolve(root, path), 'utf8');

describe('model list', () => {
  it('matches the fixtures and the validated YOLOv8n files', () => {
    const validated = read('../results/corrected/yolo_onnx_validation.csv');
    for (const ds of DATASETS) {
      const fixture = JSON.parse(read(`public/fixtures/${ds}.json`));
      for (const task of ['detector', 'classifier'] as const) {
        expect(fixture[task].file.endsWith(`/${MODELS[ds][task].file}`)).toBe(true);
        expect(MODELS[ds][task].sha256).toBe(fixture[task].sha256);
      }
      expect(MODELS[ds].detClasses).toEqual(fixture.detector.classes);
      expect(MODELS[ds].clsClasses).toEqual(fixture.classifier.classes);
      expect(validated).toContain(`models/yolo/onnx/${MODELS[ds].detector.file}`);
      expect(MODELS[ds].classifier.file).toBe(`${ds}_mobilenet_v3_large_fp32_sanitized.onnx`);
    }
  });

  it('looks for each model in a folder named after its dataset', () => {
    const want = 'https://example.test/resolve/main/DAGM/DAGM_yolov8n.onnx';
    expect(modelUrl('DAGM', 'detector', 'https://example.test/resolve/main')).toBe(want);
    expect(modelUrl('DAGM', 'detector', 'https://example.test/resolve/main/')).toBe(want);
  });
});

describe('classifier resize', () => {
  it('gives the same bytes as the reference code in demo/README.md', () => {
    const code = read('README.md').split('<!-- resize-code:start -->')[1]!.split('<!-- resize-code:end -->')[0]!;
    const reference = new Function(`${code.replace(/```(js)?/g, '')}; return resizeBilinearAA;`)();
    for (const [w, h] of [[200, 200], [640, 640], [97, 53], [300, 1200], [224, 500], [500, 224]] as const) {
      const rgb = Uint8Array.from({ length: w * h * 3 }, (_, i) => (i * 7919) % 256);
      expect(resizeBilinearAA(rgb, w, h, 224, 224)).toEqual(reference(rgb, w, h, 224, 224));
    }
  });
});

describe('verdict', () => {
  const evidence = (clsName: string, ...boxScores: number[]) => ({ clsName, boxScores });

  it('fails DAGM and KSDD2 on a box or on the classifier', () => {
    expect(verdict('DAGM', evidence('non_defective', 0.2), 0.25).label).toBe('PASS');
    expect(verdict('DAGM', evidence('non_defective', 0.3), 0.25).label).toBe('FAIL');
    expect(verdict('KSDD2', evidence('defective'), 0.25).label).toBe('FAIL');
  });

  it('gives the defect type on NEU-DET and flags on boxes only', () => {
    expect(verdict('NEU-DET', evidence('patches'), 0.25)).toMatchObject({ label: 'patches', flagged: false });
    expect(verdict('NEU-DET', evidence('patches', 0.25), 0.25).flagged).toBe(true);
  });

  it('counts missed defects and false alarms at the given threshold', () => {
    const records = [
      { ...evidence('non_defective', 0.5), totalMs: 1, truthDefective: true },
      { ...evidence('non_defective', 0.5), totalMs: 1, truthDefective: false },
    ];
    expect(lineCounts('DAGM', records, 0.25)).toEqual({ inspected: 2, flagged: 2, missed: 0, falseAlarms: 1 });
    expect(lineCounts('DAGM', records, 0.9)).toEqual({ inspected: 2, flagged: 0, missed: 1, falseAlarms: 0 });
  });

  it('uses nearest-rank percentiles', () => {
    const values = Array.from({ length: 20 }, (_, i) => 20 - i);
    expect([percentile(values, 50), percentile(values, 95)]).toEqual([10, 19]);
  });
});
