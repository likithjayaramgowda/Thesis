export type Dataset = 'NEU-DET' | 'DAGM' | 'KSDD2';
export type Task = 'detector' | 'classifier';
export const DATASETS: Dataset[] = ['NEU-DET', 'DAGM', 'KSDD2'];

/**
 * Where the ONNX files are fetched from. The file name is appended to it.
 * `{dataset}` and `{task}` (detector | classifier) are replaced, for one repository per model or dataset.
 * Default: the local models/ folder, served by the Vite plugin in vite.config.ts.
 */
export const MODEL_BASE_URL: string = import.meta.env?.VITE_MODEL_BASE_URL || '/models/';

export interface ModelFile { file: string; bytes: number; sha256: string }
export interface DatasetModels { detector: ModelFile; classifier: ModelFile; detClasses: string[]; clsClasses: string[] }

const NEU = ['crazing', 'inclusion', 'patches', 'pitted_surface', 'rolled_in_scale'];
const BINARY = ['defective', 'non_defective'];

export const MODELS: Record<Dataset, DatasetModels> = {
  'NEU-DET': {
    detector: { file: 'NEU-DET_yolov8n.onnx', bytes: 12312407, sha256: 'b098583221f2f879d91ff9bacbcc714668efb9fa57ac098c65907ad51cf16860' },
    classifier: { file: 'NEU-DET_mobilenet_v3_large_fp32_sanitized.onnx', bytes: 17095604, sha256: '5e5bbca8c5082b8a2e481bef231f369734bfac64b92e0bcb07c906369f2fdeb3' },
    detClasses: [...NEU, 'scratched'],
    clsClasses: NEU,
  },
  'DAGM': {
    detector: { file: 'DAGM_yolov8n.onnx', bytes: 12308357, sha256: '4181907bb31fc113d473d5870fe0b6f51a89d053f011e69167bb5d201753a640' },
    classifier: { file: 'DAGM_mobilenet_v3_large_fp32_sanitized.onnx', bytes: 17080230, sha256: '2c54f69716ddc90c126c6a49a084a3bd7ee9f3a660869761f8aa6d11a8458abf' },
    detClasses: ['defect'],
    clsClasses: BINARY,
  },
  'KSDD2': {
    detector: { file: 'KSDD2_yolov8n.onnx', bytes: 12308359, sha256: 'c6a1628394a55b5ef335a3c10640e61134cc869048cf49c2b908a180150c64ba' },
    classifier: { file: 'KSDD2_mobilenet_v3_large_fp32_sanitized.onnx', bytes: 17080230, sha256: '65f2bcf4c3c2bee3358f404fe49f5cd4dd52c1c54498ab6a9f1f2f38eaeb3a19' },
    detClasses: ['defect'],
    clsClasses: BINARY,
  },
};

export function modelUrl(dataset: Dataset, task: Task, base = MODEL_BASE_URL): string {
  const folder = base.replaceAll('{dataset}', dataset).replaceAll('{task}', task);
  return `${folder.replace(/\/?$/, '/')}${MODELS[dataset][task].file}`;
}
