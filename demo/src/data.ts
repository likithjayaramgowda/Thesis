// Every number the guide panel shows is read from a CSV in results/corrected/ at build time.
import accuracyClassification from '../../results/corrected/accuracy_classification.csv?raw';
import preprocessingCheck from '../../results/corrected/demo_preprocessing_check.csv?raw';
import yoloValidation from '../../results/corrected/yolo_onnx_validation.csv?raw';
import leakage from '../../results/corrected/ksdd2_leakage_counts.csv?raw';
import parityWasm from '../../results/corrected/demo_browser_parity.csv?raw';
import parityWebgpu from '../../results/corrected/demo_browser_parity_webgpu.csv?raw';
import type { Dataset } from './config';

type Row = Record<string, string>;

/** Minimal CSV reader: header row, comma separated, double-quoted fields allowed. */
export function parseCsv(text: string): Row[] {
  const rows: string[][] = [];
  let row: string[] = [];
  let field = '';
  let quoted = false;
  for (let i = 0; i < text.length; i++) {
    const c = text[i]!;
    if (quoted) {
      if (c === '"' && text[i + 1] === '"') { field += '"'; i++; }
      else if (c === '"') quoted = false;
      else field += c;
    } else if (c === '"') quoted = true;
    else if (c === ',') { row.push(field); field = ''; }
    else if (c === '\n' || c === '\r') {
      if (c === '\r' && text[i + 1] === '\n') i++;
      row.push(field); field = '';
      if (row.some((f) => f !== '')) rows.push(row);
      row = [];
    } else field += c;
  }
  if (field !== '' || row.length) { row.push(field); rows.push(row); }
  const [header = [], ...body] = rows;
  return body.map((r) => Object.fromEntries(header.map((h, i) => [h, r[i] ?? ''])));
}

const find = (rows: Row[], where: Row): Row => {
  const hit = rows.find((r) => Object.entries(where).every(([k, v]) => r[k] === v));
  if (!hit) throw new Error(`no row ${JSON.stringify(where)} in CSV`);
  return hit;
};

export const SOURCES = {
  counts: 'results/corrected/accuracy_classification.csv',
  classifier: 'results/corrected/demo_preprocessing_check.csv',
  detector: 'results/corrected/yolo_onnx_validation.csv',
  leakage: 'results/corrected/ksdd2_leakage_counts.csv',
  parity: 'results/corrected/demo_browser_parity.csv',
  parityWebgpu: 'results/corrected/demo_browser_parity_webgpu.csv',
} as const;

export interface DatasetFigures {
  /** Test images the models were scored on (source images; one NEU-DET image has several crops). */
  images: number;
  /** Classifier samples; differs from `images` for NEU-DET, which is scored on crops. */
  crops: number;
  classes: number;
  evaluationSet: string;
  /** test_accuracy of MobileNetV3-L in accuracy_classification.csv. */
  testAccuracy: string;
  classifierAccuracy: string;
  classifierN: number;
  detectorMap50: string;
  detectorN: number;
}

export interface Figures {
  datasets: Record<Dataset, DatasetFigures>;
  ksdd2: { leakedTestImages: number; testImages: number; cleanImages: number };
  parity: { images: number; failures: number; webgpuFailedOn: string[]; webgpuFailures: number };
}

export function figures(): Figures {
  const counts = parseCsv(accuracyClassification);
  const classifier = parseCsv(preprocessingCheck);
  const detector = parseCsv(yoloValidation);
  const datasets = {} as Record<Dataset, DatasetFigures>;
  for (const ds of ['NEU-DET', 'DAGM', 'KSDD2'] as const) {
    const c = find(counts, { dataset: ds, model: 'mobilenet_v3_large' });
    const k = find(classifier, { dataset: ds, model: 'mobilenet_v3_large' });
    const d = find(detector, { dataset: ds, model: 'yolov8n' });
    datasets[ds] = {
      images: Number(c.n_source_images),
      crops: Number(c.n_samples),
      classes: Number(c.num_classes),
      evaluationSet: c.evaluation_set!,
      testAccuracy: c.test_accuracy!,
      classifierAccuracy: k.accuracy!,
      classifierN: Number(k.n_images),
      detectorMap50: d.onnx_fp32_map50!,
      detectorN: Number(d.n_images),
    };
  }
  const leak = find(parseCsv(leakage), { source: 'datasets/KSDD2/labels/train.cache' });
  const wasm = parseCsv(parityWasm).filter((r) => r.provider === 'wasm');
  const gpu = parseCsv(parityWebgpu);
  return {
    datasets,
    ksdd2: {
      leakedTestImages: Number(leak.full_test_images_found),
      testImages: Number(leak.full_test_images),
      cleanImages: Number(leak.clean_images),
    },
    parity: {
      images: Number(wasm[0]!.n_images),
      failures: wasm.reduce((n, r) => n + Number(r.n_failures), 0),
      webgpuFailedOn: gpu.filter((r) => Number(r.n_failures) > 0).map((r) => r.dataset!),
      webgpuFailures: gpu.reduce((n, r) => n + Number(r.n_failures), 0),
    },
  };
}
